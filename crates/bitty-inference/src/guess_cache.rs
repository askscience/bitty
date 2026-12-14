//! Guesses for the next tokens taken from text already seen, with no model.
//!
//! The ring pays the network once per pass, whatever the number of tokens in it, so every
//! guess that turns out right saves a whole trip. The guesses here cost nothing to make:
//!
//! - [`lookup_in_text`] finds the last few tokens earlier in the request itself (its prompt
//!   and what the model has written so far) and proposes what followed them there. Models
//!   copy a lot from what they were given: quotes, summaries, code, corrections.
//! - [`GuessHistory`] does the same in the answers the ring gave before, so a phrase or a
//!   format that keeps coming back is guessed from the second time on.
//!
//! A guess never changes the text: the workers check it, and it is kept only while it is the
//! token the model itself chooses.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// The longest run of tokens looked for. Three tokens are rarely found by chance.
const LONGEST_MATCH: usize = 3;
/// The shortest run of tokens that is worth a guess inside the request. One token alone
/// finds anything.
const SHORTEST_MATCH: usize = 2;
/// Tokens kept in the history unless `BITTY_GUESS_HISTORY_TOKENS` says otherwise: about 4 MB.
const DEFAULT_HISTORY_TOKENS: usize = 1 << 20;
/// Places remembered for each run of three tokens of the recent answers: the most recent ones.
const PLACES_PER_KEY: usize = 8;
/// Marks the boundary between two answers in the history: no guess runs across it.
const BOUNDARY: u32 = u32::MAX;
/// The start of the history file, followed by a version, the token count and the tokens; from
/// version 2 on, the answer count and the score of each answer.
const FILE_MAGIC: &[u8; 4] = b"BGHC";
const FILE_VERSION: u32 = 2;

/// What `BITTY_GUESS_CACHE` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuessCacheMode {
    /// No guesses from text.
    Off,
    /// Only guesses from the request itself: nothing is kept after it.
    Request,
    /// Guesses from the request and from the answers given before. The default.
    All,
}

pub fn guess_cache_mode() -> GuessCacheMode {
    parse_mode(std::env::var("BITTY_GUESS_CACHE").ok().as_deref())
}

fn parse_mode(value: Option<&str>) -> GuessCacheMode {
    match value
        .map(|value| value.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("off" | "0" | "no" | "false" | "none") => GuessCacheMode::Off,
        Some("request") => GuessCacheMode::Request,
        _ => GuessCacheMode::All,
    }
}

/// Up to `count` tokens that followed the last tokens of `text` the last time they appeared
/// earlier in it. Tries the last three tokens first, then the last two; `None` when neither
/// appears before.
pub fn lookup_in_text(text: &[u32], count: usize) -> Option<Vec<u32>> {
    find_in_text(text, count).map(|(_, guesses)| guesses)
}

/// [`lookup_in_text`], with the place in `text` the guesses were taken from.
fn find_in_text(text: &[u32], count: usize) -> Option<(usize, Vec<u32>)> {
    if count == 0 {
        return None;
    }
    for length in (SHORTEST_MATCH..=LONGEST_MATCH).rev() {
        if text.len() <= length {
            continue;
        }
        let key = &text[text.len() - length..];
        // the most recent place first: the nearer text is the more likely to repeat
        let found = (0..text.len() - length)
            .rev()
            .find(|&start| &text[start..start + length] == key);
        if let Some(start) = found {
            let from = start + length;
            let end = (from + count).min(text.len());
            if from < end {
                return Some((from, text[from..end].to_vec()));
            }
        }
    }
    None
}

/// How far around the place a copy had reached the last token is looked for, once the last
/// two tokens are found nowhere: a corrected word is seldom more tokens than this away from
/// the one it replaces.
const NEAR_BEHIND: usize = 2;
const NEAR_AHEAD: usize = 8;

/// The guesses of one request from its own text, which keeps track of where in that text
/// the model was copying from.
///
/// [`lookup_in_text`] loses a copy as soon as the model changes a word: the last three
/// tokens, and often the last two, are then found nowhere. A model that corrects a text goes
/// on copying right after the word it changed, so when nothing else is found the last token
/// alone is looked for near the place the copy had reached, and what follows it there is
/// sent. Alone and anywhere it would find anything; there it is seldom wrong.
#[derive(Clone, Debug, Default)]
pub struct TextLookup {
    /// Where in the text the next token would be if the copy went on.
    next_source: Option<usize>,
}

impl TextLookup {
    pub fn new() -> Self {
        Self::default()
    }

    /// Up to `count` guesses for what follows `text`.
    pub fn propose(&mut self, text: &[u32], count: usize) -> Option<Vec<u32>> {
        if let Some((from, guesses)) = find_in_text(text, count) {
            self.next_source = Some(from);
            return Some(guesses);
        }
        let (Some(hint), Some(&last)) = (self.next_source, text.last()) else {
            return None;
        };
        if count == 0 {
            return None;
        }
        // positions before the last token only: it cannot be found in itself
        let window = hint.saturating_sub(NEAR_BEHIND)..(hint + NEAR_AHEAD).min(text.len() - 1);
        let at = window
            .clone()
            .find(|&place| place >= hint && text[place] == last)
            .or_else(|| window.rev().find(|&place| text[place] == last))?;
        let from = at + 1;
        let end = (from + count).min(text.len());
        if from >= end {
            return None;
        }
        self.next_source = Some(from);
        Some(text[from..end].to_vec())
    }

    /// Tells the lookup how many tokens the last pass added to the text: the copy has moved
    /// on by as many.
    pub fn advance(&mut self, added: usize) {
        if let Some(next) = self.next_source.as_mut() {
            *next += added;
        }
    }
}

/// The answers the ring gave before, as token ids, and the places where a guess can start,
/// sorted by the tokens that follow each one (a suffix array): a guess comes from the longest
/// run of tokens that ends the text and was seen before, not only from its last three tokens.
///
/// The sorted places cost four bytes a token beside the token itself. The answers added since
/// they were last sorted have a small index of their own, until the places are sorted again,
/// off the request when the history is large.
///
/// Every answer has a score: the tokens it saved, each time its guesses were kept, and one for
/// each time the same answer was given again. Past the limit the history keeps the answers that
/// served most, and the newest among the ones that never did, down to half the limit; before
/// that every score is halved, so what served long ago gives way to what serves now.
#[derive(Debug)]
pub struct GuessHistory {
    tokens: Vec<u32>,
    /// The places before `sorted_end` with at least one token to guess after three, in the
    /// order of the tokens that follow them, up to [`HISTORY_RUN`] and never past a boundary;
    /// equal runs by place.
    sorted: Vec<u32>,
    sorted_end: usize,
    /// Where each run of three tokens appears from `recent_start` on: the answers added since
    /// the places were sorted.
    recent: HashMap<[u32; 3], Vec<u32>>,
    recent_start: usize,
    /// The places being sorted on another thread, for the tokens before `end`.
    sorting: Option<Sorting>,
    /// Changes when old answers are dropped: places sorted before do not hold any more.
    generation: u64,
    /// One entry per answer, in the order of `tokens`.
    answers: Vec<KeptAnswer>,
    /// The answer with each content, to give a repeated one its score instead of a copy.
    by_content: HashMap<u64, u64>,
    next_id: u64,
    limit: usize,
    file: Option<PathBuf>,
    /// Answers added since the history was last written to its file.
    unsaved: usize,
}

#[derive(Debug)]
struct Sorting {
    generation: u64,
    end: usize,
    handle: std::thread::JoinHandle<Vec<u32>>,
}

#[derive(Clone, Copy, Debug)]
struct KeptAnswer {
    /// Stays the same while the answer is kept, whatever is dropped before it.
    id: u64,
    /// Where it starts in `tokens`.
    start: u32,
    /// What it served: tokens kept from its guesses, and repeats.
    score: f32,
}

/// A guess from the history, and the answer it came from: [`GuessHistory::credit`] takes it
/// with the tokens that were kept.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryGuess {
    pub tokens: Vec<u32>,
    pub answer: u64,
    /// The chance of each token given the ones before it: the share of the places of the run
    /// that go on with it, less sure when the run is short or found in few places.
    pub chances: Vec<f32>,
}

/// A place of an answer whose guesses were wrong in this request weighs this much less for
/// each time, so the guesses move to another version of the answer.
const MISS_FADE: f32 = 0.25;

/// The longest run of tokens compared in the history: a match this long is as good as a
/// longer one.
const HISTORY_RUN: usize = 32;
/// The end of the prompt kept before each answer: the end of the question and the turn
/// markers, so that the same question guesses its answer from the first token.
const LEAD_TOKENS: usize = 16;
/// A history this small sorts its places at once; a larger one on another thread.
const SORT_IN_PLACE: usize = 1 << 18;
/// The answers added since the last sort are sorted with the rest once they are this share of
/// the history (or [`RECENT_AT_LEAST`] tokens): their index costs far more than sorted places.
const RECENT_SHARE: usize = 32;
const RECENT_AT_LEAST: usize = 1 << 14;
/// Places weighed for one guess at most: a common run of three is in thousands of places.
const PLACES_WEIGHED: usize = 256;

impl GuessHistory {
    /// An empty history of at most `limit` tokens, kept only in memory.
    pub fn new(limit: usize) -> Self {
        Self {
            tokens: Vec::new(),
            sorted: Vec::new(),
            sorted_end: 0,
            recent: HashMap::new(),
            recent_start: 0,
            sorting: None,
            generation: 0,
            answers: Vec::new(),
            by_content: HashMap::new(),
            next_id: 0,
            limit: limit.max(LONGEST_MATCH * 4),
            file: None,
            unsaved: 0,
        }
    }

    /// The history saved in `file`, or an empty one when there is none or it cannot be read.
    /// [`GuessHistory::save`] writes it back there. The limit is `BITTY_GUESS_HISTORY_TOKENS`.
    pub fn open(file: impl Into<PathBuf>) -> Self {
        let file = file.into();
        let limit = std::env::var("BITTY_GUESS_HISTORY_TOKENS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_HISTORY_TOKENS);
        let mut history = Self::new(limit);
        if let Some((tokens, scores)) = read_history(&file) {
            history.tokens = tokens;
            history.rebuild_answers(&scores);
            history.trim();
            history.sort_now();
        }
        history.file = Some(file);
        history
    }

    /// Tokens held, boundaries included.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Adds an answer: `lead` is the end of the prompt it answered (the end of the question
    /// and the turn markers of the chat template), so that its first tokens can be guessed
    /// too; `answer` is what the model wrote. An answer that is already there gets a point
    /// instead of a copy.
    pub fn add(&mut self, lead: &[u32], answer: &[u32]) {
        self.collect_sorting();
        if answer.is_empty() {
            return;
        }
        let lead = &lead[lead.len().saturating_sub(LEAD_TOKENS)..];
        let content: Vec<u32> = lead
            .iter()
            .chain(answer)
            .copied()
            .filter(|token| *token != BOUNDARY)
            .collect();
        let hash = content_hash(&content);
        if let Some(position) = self
            .by_content
            .get(&hash)
            .and_then(|id| self.position_of(*id))
            .filter(|position| self.content_of(*position) == content.as_slice())
        {
            self.answers[position].score += 1.0;
            self.unsaved += 1;
            return;
        }
        let start = self.tokens.len();
        self.tokens.extend(&content);
        self.tokens.push(BOUNDARY);
        let id = self.next_id;
        self.next_id += 1;
        self.answers.push(KeptAnswer {
            id,
            start: start as u32,
            score: 0.0,
        });
        self.by_content.insert(hash, id);
        self.unsaved += 1;
        if self.tokens.len() > self.limit {
            self.trim();
        } else {
            self.index_recent(start);
        }
        let unsorted = self.tokens.len() - self.sorted_end;
        if self.sorting.is_none()
            && unsorted >= RECENT_AT_LEAST.max(self.tokens.len() / RECENT_SHARE)
        {
            self.start_sorting();
        }
    }

    /// Up to `count` tokens that followed the end of `text` in earlier answers.
    pub fn propose(&self, text: &[u32], count: usize) -> Option<Vec<u32>> {
        self.propose_from(text, count).map(|guess| guess.tokens)
    }

    /// [`GuessHistory::propose`] with the answer the guess comes from. The guess follows the
    /// longest run of at least three tokens that ends `text` and appears in the history; of
    /// the places where it appears, the continuation with the most weight wins, each place
    /// weighing one and the score of its answer; among equals, the most recent.
    pub fn propose_from(&self, text: &[u32], count: usize) -> Option<HistoryGuess> {
        self.propose_avoiding(text, count, &HashMap::new())
    }

    /// [`GuessHistory::propose_from`] where each answer in `misses` weighs less for every time
    /// its guesses were wrong in this request: when the model takes another way than an
    /// earlier answer, the guesses follow another version that it matches.
    pub fn propose_avoiding(
        &self,
        text: &[u32],
        count: usize,
        misses: &HashMap<u64, u32>,
    ) -> Option<HistoryGuess> {
        if count == 0
            || text.len() < LONGEST_MATCH
            || text[text.len() - LONGEST_MATCH..].contains(&BOUNDARY)
        {
            return None;
        }
        // the longest run in the sorted places, and where it is
        let (sorted_run, range) = self.longest_sorted(text);
        // the places of the recent answers, with the length of their run
        let recent = self.recent_matches(text);
        let longest = recent
            .iter()
            .map(|(_, length)| *length)
            .max()
            .unwrap_or(0)
            .max(sorted_run);
        if longest == 0 {
            return None;
        }
        // where the guess would start, for every place with the longest run
        let mut follows: Vec<usize> = Vec::new();
        if sorted_run == longest {
            let places = &self.sorted[range];
            let step = places.len().div_ceil(PLACES_WEIGHED).max(1);
            follows.extend(
                places
                    .iter()
                    .step_by(step)
                    .map(|place| *place as usize + longest),
            );
        }
        follows.extend(
            recent
                .iter()
                .filter(|(_, length)| *length >= longest)
                .map(|(next, _)| *next),
        );
        // the weight of each place, then of each first token and its most recent place
        let weighed: Vec<(usize, f32)> = follows
            .into_iter()
            .filter(|next| self.tokens[*next] != BOUNDARY)
            .map(|next| {
                let answer = &self.answers[self.answer_at(next)];
                let missed = misses.get(&answer.id).copied().unwrap_or(0);
                (
                    next,
                    (1.0 + answer.score) * MISS_FADE.powi(missed.min(16) as i32),
                )
            })
            .collect();
        let mut votes: HashMap<u32, (f32, usize)> = HashMap::new();
        for &(next, weight) in &weighed {
            let token = self.tokens[next];
            let entry = votes.entry(token).or_insert((0.0, next));
            entry.0 += weight;
            entry.1 = entry.1.max(next);
        }
        let (_, (_, from)) = votes.into_iter().max_by(|a, b| {
            (a.1 .0, a.1 .1)
                .partial_cmp(&(b.1 .0, b.1 .1))
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        let tokens: Vec<u32> = self.tokens[from..]
            .iter()
            .take(count)
            .take_while(|token| **token != BOUNDARY)
            .copied()
            .collect();
        let answer = self.answers[self.answer_at(from)].id;
        // each token: the weight of the places that go on with it, of the ones that agreed so
        // far, with a doubt that a long run removes and that fades as they keep agreeing
        let first_doubt = LONGEST_MATCH as f32 / longest as f32;
        let mut agreeing = weighed;
        let mut chances = Vec::with_capacity(tokens.len());
        for (offset, token) in tokens.iter().enumerate() {
            let before: f32 = agreeing.iter().map(|(_, weight)| weight).sum();
            agreeing.retain(|(next, _)| self.tokens.get(next + offset) == Some(token));
            let after: f32 = agreeing.iter().map(|(_, weight)| weight).sum();
            chances.push(after / (before + first_doubt / (offset + 1) as f32));
        }
        (!tokens.is_empty()).then_some(HistoryGuess {
            tokens,
            answer,
            chances,
        })
    }

    /// Counts `kept` tokens that the guesses of `answer` saved. An answer dropped since does
    /// not count.
    pub fn credit(&mut self, answer: u64, kept: usize) {
        self.collect_sorting();
        if kept == 0 {
            return;
        }
        if let Some(position) = self.position_of(answer) {
            self.answers[position].score += kept as f32;
            self.unsaved += 1;
        }
    }

    /// The bytes the history holds in memory, about: the tokens, the sorted places, the index
    /// of the recent answers and the answers.
    pub fn held_bytes(&self) -> usize {
        let recent: usize = self
            .recent
            .values()
            .map(|places| places.capacity() * 4 + 24 + 12 + 8)
            .sum();
        self.tokens.capacity() * 4
            + self.sorted.capacity() * 4
            + recent
            + self.answers.capacity() * std::mem::size_of::<KeptAnswer>()
            + self.by_content.capacity() * 24
    }

    /// Sorts every place now, the answers added last too: for measurements and tests.
    /// Requests never wait for a sort.
    pub fn sort_all(&mut self) {
        self.finish_sorting();
        self.sort_now();
    }

    /// Waits for the places being sorted on another thread, if any: for measurements and
    /// tests. Requests never wait for them.
    pub fn finish_sorting(&mut self) {
        if let Some(sorting) = self.sorting.take() {
            let generation = sorting.generation;
            let end = sorting.end;
            if let Ok(sorted) = sorting.handle.join() {
                self.take_sorted(generation, end, sorted);
            }
        }
    }

    /// Writes the history to its file when something changed since the last time. The file
    /// is written beside and then renamed, so it is never seen half written.
    pub fn save(&mut self) -> std::io::Result<()> {
        let Some(file) = self.file.clone() else {
            return Ok(());
        };
        if self.unsaved == 0 {
            return Ok(());
        }
        let scores: Vec<f32> = self.answers.iter().map(|answer| answer.score).collect();
        write_history(&file, &self.tokens, &scores)?;
        self.unsaved = 0;
        Ok(())
    }

    /// The longest run that ends `text` among the sorted places, of at least three tokens and
    /// with a token after it, and the range of the places that start with it. A run found
    /// means every shorter end of it is found too, so the length is searched by halves.
    fn longest_sorted(&self, text: &[u32]) -> (usize, std::ops::Range<usize>) {
        let most = (HISTORY_RUN - 1).min(text.len());
        let mut found = (0, 0..0);
        let (mut low, mut high) = (LONGEST_MATCH, most);
        while low <= high {
            let length = (low + high) / 2;
            let range = self.sorted_range(&text[text.len() - length..]);
            // the places with nothing after the run come first in the range
            let followed = range.end > range.start
                && run_at(&self.tokens, self.sorted[range.end - 1] as usize).len() > length;
            if followed {
                let start = self.sorted[range.clone()]
                    .partition_point(|place| run_at(&self.tokens, *place as usize).len() <= length);
                found = (length, range.start + start..range.end);
                low = length + 1;
            } else {
                high = length - 1;
            }
        }
        found
    }

    /// The sorted places that start with `pattern`.
    fn sorted_range(&self, pattern: &[u32]) -> std::ops::Range<usize> {
        use std::cmp::Ordering;
        let order = |place: &u32| {
            let run = run_at(&self.tokens, *place as usize);
            let shared = run.len().min(pattern.len());
            match run[..shared].cmp(&pattern[..shared]) {
                Ordering::Equal if run.len() < pattern.len() => Ordering::Less,
                Ordering::Equal => Ordering::Equal,
                other => other,
            }
        };
        let start = self
            .sorted
            .partition_point(|place| order(place) == Ordering::Less);
        let end = self
            .sorted
            .partition_point(|place| order(place) != Ordering::Greater);
        start..end
    }

    /// The places of the recent answers that the end of `text` leads to, each with the length
    /// of the run before it.
    fn recent_matches(&self, text: &[u32]) -> Vec<(usize, usize)> {
        let key: [u32; 3] = match text[text.len() - LONGEST_MATCH..].try_into() {
            Ok(key) => key,
            Err(_) => return Vec::new(),
        };
        let Some(places) = self.recent.get(&key) else {
            return Vec::new();
        };
        places
            .iter()
            .map(|place| *place as usize)
            // a run with nothing after it is no guess
            .filter(|place| {
                self.tokens
                    .get(place + LONGEST_MATCH)
                    .is_some_and(|token| *token != BOUNDARY)
            })
            .map(|place| {
                let mut length = LONGEST_MATCH;
                while length < HISTORY_RUN - 1
                    && length < text.len()
                    && place + LONGEST_MATCH > length
                    && self.tokens[place + LONGEST_MATCH - length - 1]
                        == text[text.len() - length - 1]
                {
                    length += 1;
                }
                (place + LONGEST_MATCH, length)
            })
            .collect()
    }

    /// Sorts every place now, on this thread.
    fn sort_now(&mut self) {
        self.sorting = None;
        let end = self.tokens.len();
        let sorted = sort_places(&self.tokens, end);
        let generation = self.generation;
        self.take_sorted(generation, end, sorted);
    }

    /// Sorts every place, on another thread when the history is large.
    fn start_sorting(&mut self) {
        let end = self.tokens.len();
        if end <= SORT_IN_PLACE {
            self.sort_now();
            return;
        }
        let tokens = self.tokens.clone();
        let handle = std::thread::spawn(move || sort_places(&tokens, end));
        self.sorting = Some(Sorting {
            generation: self.generation,
            end,
            handle,
        });
    }

    /// Takes the places sorted on another thread when they are ready.
    fn collect_sorting(&mut self) {
        if self
            .sorting
            .as_ref()
            .is_some_and(|sorting| sorting.handle.is_finished())
        {
            self.finish_sorting();
        }
    }

    /// The places sorted for the tokens before `end`, unless old answers were dropped since:
    /// the answers after `end` keep an index of their own.
    fn take_sorted(&mut self, generation: u64, end: usize, sorted: Vec<u32>) {
        if generation != self.generation {
            return;
        }
        self.sorted = sorted;
        self.sorted_end = end;
        self.recent = HashMap::new();
        self.recent_start = end;
        self.index_recent(end);
    }

    /// The answer that holds the token at `place`.
    fn answer_at(&self, place: usize) -> usize {
        self.answers
            .partition_point(|answer| answer.start as usize <= place)
            .saturating_sub(1)
    }

    fn position_of(&self, id: u64) -> Option<usize> {
        self.answers
            .binary_search_by_key(&id, |answer| answer.id)
            .ok()
    }

    /// The tokens of the answer at `position`, without its boundary.
    fn content_of(&self, position: usize) -> &[u32] {
        let start = self.answers[position].start as usize;
        let end = self
            .answers
            .get(position + 1)
            .map_or(self.tokens.len(), |next| next.start as usize);
        &self.tokens[start..end.saturating_sub(1).max(start)]
    }

    /// The answers of `tokens`, with the scores read from a file (missing ones are 0).
    fn rebuild_answers(&mut self, scores: &[f32]) {
        self.answers.clear();
        let mut start = 0usize;
        for (place, token) in self.tokens.iter().enumerate() {
            if *token == BOUNDARY {
                let id = self.next_id;
                self.next_id += 1;
                self.answers.push(KeptAnswer {
                    id,
                    start: start as u32,
                    score: scores.get(self.answers.len()).copied().unwrap_or(0.0),
                });
                start = place + 1;
            }
        }
        // a history that does not end on a boundary loses its unfinished end
        self.tokens.truncate(start);
        self.rehash();
    }

    fn rehash(&mut self) {
        self.by_content = (0..self.answers.len())
            .map(|position| {
                (
                    content_hash(self.content_of(position)),
                    self.answers[position].id,
                )
            })
            .collect();
    }

    /// Past the limit: halves every score, then keeps the answers that served most, the
    /// newest first among equals, down to half the limit, in their order. The places are
    /// sorted again; until then only the answers added after count.
    fn trim(&mut self) {
        if self.tokens.len() <= self.limit {
            return;
        }
        for answer in &mut self.answers {
            answer.score /= 2.0;
        }
        let sizes: Vec<usize> = (0..self.answers.len())
            .map(|position| self.content_of(position).len() + 1)
            .collect();
        let mut ranked: Vec<usize> = (0..self.answers.len()).collect();
        ranked.sort_by(|a, b| {
            let (a, b) = (&self.answers[*a], &self.answers[*b]);
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.id.cmp(&a.id))
        });
        let mut keep = vec![false; self.answers.len()];
        let mut room = self.limit / 2;
        for position in ranked {
            if sizes[position] <= room {
                room -= sizes[position];
                keep[position] = true;
            }
        }
        let mut tokens = Vec::with_capacity(self.limit / 2);
        let mut answers = Vec::new();
        for (position, kept) in keep.iter().enumerate() {
            if !kept {
                continue;
            }
            let mut answer = self.answers[position];
            let content = self.content_of(position);
            answer.start = tokens.len() as u32;
            tokens.extend_from_slice(content);
            tokens.push(BOUNDARY);
            answers.push(answer);
        }
        self.tokens = tokens;
        self.answers = answers;
        self.rehash();
        self.generation += 1;
        self.sorting = None;
        self.sorted = Vec::new();
        self.sorted_end = 0;
        self.recent = HashMap::new();
        self.recent_start = self.tokens.len();
        self.start_sorting();
    }

    /// Indexes the runs of three tokens from `start` on, for the answers not sorted yet.
    fn index_recent(&mut self, start: usize) {
        let first = start
            .saturating_sub(LONGEST_MATCH - 1)
            .max(self.recent_start);
        for place in first..self.tokens.len().saturating_sub(LONGEST_MATCH - 1) {
            let window = &self.tokens[place..place + LONGEST_MATCH];
            if window.contains(&BOUNDARY) {
                continue;
            }
            let key: [u32; 3] = window.try_into().expect("three tokens");
            let places = self.recent.entry(key).or_default();
            if places.last() == Some(&(place as u32)) {
                continue;
            }
            places.push(place as u32);
            if places.len() > PLACES_PER_KEY {
                places.remove(0);
            }
        }
    }
}

/// The tokens from `place` on that the sorted places are ordered by: at most [`HISTORY_RUN`],
/// never past the end of the answer.
fn run_at(tokens: &[u32], place: usize) -> &[u32] {
    let rest = &tokens[place..tokens.len().min(place + HISTORY_RUN)];
    let end = rest
        .iter()
        .position(|token| *token == BOUNDARY)
        .unwrap_or(rest.len());
    &rest[..end]
}

/// Every place before `end` with three tokens and one more to guess after them, in the order
/// of the tokens that follow it; equal runs by place.
///
/// The first three tokens of each place are packed in one number and sorted next to it, which
/// keeps the sort in the cache; only places that share them are compared further, in the
/// tokens. A vocabulary too large to pack compares in the tokens from the start.
fn sort_places(tokens: &[u32], end: usize) -> Vec<u32> {
    const BITS: u32 = 21;
    let tokens = &tokens[..end];
    let places = (0..end.saturating_sub(LONGEST_MATCH))
        .filter(|place| !tokens[*place..*place + LONGEST_MATCH + 1].contains(&BOUNDARY));
    let after_three = |a: u32, b: u32| {
        run_at(tokens, a as usize + LONGEST_MATCH)
            .cmp(run_at(tokens, b as usize + LONGEST_MATCH))
            .then(a.cmp(&b))
    };
    if tokens
        .iter()
        .any(|token| *token != BOUNDARY && *token >= 1 << BITS)
    {
        let mut places: Vec<u32> = places.map(|place| place as u32).collect();
        places.sort_unstable_by(|a, b| {
            run_at(tokens, *a as usize)
                .cmp(run_at(tokens, *b as usize))
                .then(a.cmp(b))
        });
        return places;
    }
    let mut keyed: Vec<(u64, u32)> = places
        .map(|place| {
            let key = (tokens[place] as u64) << (2 * BITS)
                | (tokens[place + 1] as u64) << BITS
                | tokens[place + 2] as u64;
            (key, place as u32)
        })
        .collect();
    keyed.sort_unstable();
    let mut start = 0;
    while start < keyed.len() {
        let key = keyed[start].0;
        let end = start + keyed[start..].partition_point(|(other, _)| *other == key);
        if end - start > 1 {
            keyed[start..end].sort_unstable_by(|a, b| after_three(a.1, b.1));
        }
        start = end;
    }
    keyed.into_iter().map(|(_, place)| place).collect()
}

fn content_hash(tokens: &[u32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    tokens.hash(&mut hasher);
    hasher.finish()
}

/// Weight, in passes, of the chance carried over from earlier requests against the passes
/// of the request itself.
const PRIOR_PASSES: f64 = 4.0;
/// The chance that a guess is right before anything was seen: a match of three tokens.
const FIRST_CHANCE: f64 = 0.6;
/// The average time of the passes with as many guesses is a plain mean of the first ones,
/// then follows the last this many.
const TIME_MEMORY: f64 = 8.0;
/// How many times slower than expected a pass may count.
const SLOW_PASS_LIMIT: f64 = 3.0;
/// Before two sizes of pass were timed: how much longer each guess makes a pass, as a share
/// of a pass. Measured on a ring of four with three hops through a relay: about 0.2.
const ASSUMED_COST_PER_GUESS: f64 = 0.2;
/// The memory of the chance across requests fades by this much at every pass, so the leader
/// follows what it is asked now.
const CHANCE_FADE: f64 = 0.98;

/// How many guesses a pass should carry, from what passes cost on this ring and how often
/// guesses turn out right.
///
/// A pass with `k` guesses that are each right with chance `p` (as long as the ones before
/// them were) gives `(1 - p^(k+1)) / (1 - p)` tokens on average, and costs the time of a
/// pass with `k` guesses. That time is measured. A pass without guesses has its own average;
/// the passes with guesses lie on a straight line, fixed cost plus a cost for each guess,
/// fitted through the averages of every size tried, each weighed by the square of the passes
/// behind it.
/// The line and not the averages themselves is used, since on a ring with relays one slow
/// pass would otherwise decide. The count that gives the most tokens a second wins, 0
/// included: on a ring where long passes cost a lot and guesses are seldom right, no guess at
/// all is the fastest.
///
/// The times belong to one plan of the ring: [`GuessTuning::follow_plan`] forgets them when
/// it changes.
#[derive(Clone, Debug, Default)]
pub struct GuessTuning {
    plan: String,
    /// The average time of a pass in ms and the passes behind it, by the number of guesses
    /// it carried.
    times: Vec<Option<(f64, u32)>>,
    /// Guesses that were right, and passes where one was wrong, over earlier requests.
    right: f64,
    wrong: f64,
    /// The guesses of the MTP head: the tokens its probabilities promised, and the tokens kept.
    head_promised: f64,
    head_kept: f64,
    /// The same for the guesses from earlier answers.
    history_promised: f64,
    history_kept: f64,
}

/// How the guesses of one request went: guesses right, and passes where one was wrong.
#[derive(Clone, Copy, Debug, Default)]
pub struct RequestGuesses {
    pub right: usize,
    pub wrong: usize,
}

impl RequestGuesses {
    /// Counts a pass that sent `sent` guesses and kept `kept`.
    pub fn record(&mut self, sent: usize, kept: usize) {
        self.right += kept;
        if kept < sent {
            self.wrong += 1;
        }
    }
}

impl GuessTuning {
    /// Forgets the times when the ring has another plan: the passes cost something else.
    pub fn follow_plan(&mut self, plan: &str) {
        if self.plan != plan {
            self.plan = plan.to_string();
            self.times.clear();
        }
    }

    /// The time of a pass that carried `guesses` guesses. The prompt is not a pass of this
    /// kind and is not to be recorded.
    pub fn record_pass(&mut self, guesses: usize, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        // A pass far slower than expected (nodes that still read their weights from disk
        // after a start, a relay that stalled) counts as only a few times slower: once, a
        // pass of 9 s with 8 guesses made the leader stop guessing for good.
        let ms = match self.pass_ms(guesses) {
            Some(expected) => ms.min(expected * SLOW_PASS_LIMIT),
            None => ms,
        };
        if self.times.len() <= guesses {
            self.times.resize(guesses + 1, None);
        }
        let slot = &mut self.times[guesses];
        *slot = Some(match *slot {
            Some((average, passes)) => {
                let passes = passes.saturating_add(1);
                let weight = 1.0 / f64::from(passes).min(TIME_MEMORY);
                (average + (ms - average) * weight, passes)
            }
            None => (ms, 1),
        });
    }

    /// Counts the outcome of a pass with guesses for later requests.
    pub fn record_outcome(&mut self, sent: usize, kept: usize) {
        if sent == 0 {
            return;
        }
        self.right = self.right * CHANCE_FADE + kept as f64;
        self.wrong = self.wrong * CHANCE_FADE + f64::from(u8::from(kept < sent));
    }

    /// The chance that a guess is right for this request: what the request has shown, with
    /// what the earlier ones showed as a start.
    pub fn chance(&self, request: RequestGuesses) -> f64 {
        let earlier =
            (self.right + FIRST_CHANCE * PRIOR_PASSES) / (self.right + self.wrong + PRIOR_PASSES);
        let (right, wrong) = (request.right as f64, request.wrong as f64);
        ((right + earlier * PRIOR_PASSES) / (right + wrong + PRIOR_PASSES)).clamp(0.0, 0.999)
    }

    /// The time of a pass with `guesses` guesses: the average of the passes without any, and
    /// the line through the passes with some for the others. `None` before any pass was
    /// timed.
    pub fn pass_ms(&self, guesses: usize) -> Option<f64> {
        let plain = self.times.first().copied().flatten().map(|(time, _)| time);
        if guesses == 0 {
            if plain.is_some() {
                return plain;
            }
        }
        // (guesses, average, weight) of every size of pass with guesses that was timed
        let points: Vec<(f64, f64, f64)> = self
            .times
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(size, time)| {
                // an average of many passes counts far more than a single pass, which may
                // have met a slow relay
                time.map(|(time, passes)| {
                    (
                        size as f64,
                        time,
                        f64::from(passes).min(TIME_MEMORY).powi(2),
                    )
                })
            })
            .collect();
        let (base, slope) = match (points.as_slice(), plain) {
            ([], None) => return None,
            // nothing with guesses yet: each makes the pass a share longer
            ([], Some(plain)) => (plain, plain * ASSUMED_COST_PER_GUESS),
            // one size: the line from the pass without guesses to it, or the assumed share
            ([(size, time, _)], Some(plain)) => (plain, ((time - plain) / size).max(0.0)),
            ([(size, time, _)], None) => {
                let base = time / (1.0 + ASSUMED_COST_PER_GUESS * size);
                (base, base * ASSUMED_COST_PER_GUESS)
            }
            (points, _) => {
                let weight: f64 = points.iter().map(|(_, _, w)| w).sum();
                let mean_x = points.iter().map(|(x, _, w)| x * w).sum::<f64>() / weight;
                let mean_y = points.iter().map(|(_, y, w)| y * w).sum::<f64>() / weight;
                let spread: f64 = points
                    .iter()
                    .map(|(x, _, w)| w * (x - mean_x).powi(2))
                    .sum();
                let joint: f64 = points
                    .iter()
                    .map(|(x, y, w)| w * (x - mean_x) * (y - mean_y))
                    .sum();
                // a pass never gets cheaper with more tokens in it
                let slope = if spread > 0.0 {
                    (joint / spread).max(0.0)
                } else {
                    0.0
                };
                ((mean_y - slope * mean_x).max(1.0), slope)
            }
        };
        if guesses == 0 {
            return Some(base);
        }
        Some(base + slope * guesses as f64)
    }

    /// How many guesses a pass should carry, at most `limit`, when each is right with
    /// `chance`. 0 means a pass without guesses is the fastest.
    pub fn best_count(&self, chance: f64, limit: usize) -> usize {
        let tokens = |guesses: usize| {
            if chance >= 0.999 {
                guesses as f64 + 1.0
            } else {
                (1.0 - chance.powi(guesses as i32 + 1)) / (1.0 - chance)
            }
        };
        let cost = |guesses: usize| {
            self.pass_ms(guesses)
                .unwrap_or(1.0 + ASSUMED_COST_PER_GUESS * guesses as f64)
        };
        (0..=limit)
            .map(|guesses| (guesses, tokens(guesses) / cost(guesses)))
            .fold(
                (0, f64::MIN),
                |best, next| if next.1 > best.1 { next } else { best },
            )
            .0
    }

    /// Counts a pass with guesses of the MTP head: `promised` is what their probabilities said
    /// would be kept (the sum of their running products), `kept` what was.
    pub fn record_head(&mut self, promised: f64, kept: usize) {
        if promised <= 0.0 {
            return;
        }
        self.head_promised = self.head_promised * CHANCE_FADE + promised;
        self.head_kept = self.head_kept * CHANCE_FADE + kept as f64;
    }

    /// The chance that a guess of the MTP head is right, from the probability the head gave it
    /// and how far the head has been too sure or too shy on this ring.
    pub fn head_chance(&self, probability: f32) -> f64 {
        calibrated(probability, self.head_kept, self.head_promised)
    }

    /// Counts a pass with guesses from earlier answers, as [`GuessTuning::record_head`].
    pub fn record_history(&mut self, promised: f64, kept: usize) {
        if promised <= 0.0 {
            return;
        }
        self.history_promised = self.history_promised * CHANCE_FADE + promised;
        self.history_kept = self.history_kept * CHANCE_FADE + kept as f64;
    }

    /// The chance that a guess from earlier answers is right, from the chance the history
    /// gave it and how far the history has been too sure or too shy.
    pub fn history_chance(&self, chance: f32) -> f64 {
        calibrated(chance, self.history_kept, self.history_promised)
    }

    /// How many of the guesses a pass should carry, at most `limit`, when guess `i` is right
    /// with `chances[i]` given the ones before it: the count that gives the most tokens for
    /// the time a pass of that size takes on this ring. 0 means a pass without guesses.
    pub fn best_count_for(&self, chances: &[f64], limit: usize) -> usize {
        let limit = limit.min(chances.len());
        let cost = |guesses: usize| {
            self.pass_ms(guesses)
                .unwrap_or(1.0 + ASSUMED_COST_PER_GUESS * guesses as f64)
        };
        let mut best = (0, 1.0 / cost(0));
        let (mut tokens, mut all_right) = (1.0, 1.0);
        for (guesses, chance) in chances.iter().take(limit).enumerate() {
            all_right *= chance;
            tokens += all_right;
            let rate = tokens / cost(guesses + 1);
            if rate > best.1 {
                best = (guesses + 1, rate);
            }
        }
        best.0
    }

    /// One line for the log: the time of a pass by its guesses, and the chance across
    /// requests.
    pub fn summary(&self) -> String {
        let times: Vec<String> = self
            .times
            .iter()
            .enumerate()
            .filter_map(|(size, time)| {
                time.map(|(time, passes)| format!("{size}: {time:.0} ({passes})"))
            })
            .collect();
        format!(
            "ms per pass by guesses [{}], a guess is right {:.0}% of the time, the MTP head keeps {:.0}% of what it promises, earlier answers {:.0}%",
            times.join(", "),
            self.chance(RequestGuesses::default()) * 100.0,
            (self.head_kept + CALIBRATION_PRIOR) / (self.head_promised + CALIBRATION_PRIOR) * 100.0,
            (self.history_kept + CALIBRATION_PRIOR) / (self.history_promised + CALIBRATION_PRIOR)
                * 100.0
        )
    }
}

/// A few passes' worth of trust in a source of guesses before it has shown anything.
const CALIBRATION_PRIOR: f64 = 4.0;

/// `chance` scaled by how much of what a source promised it kept.
fn calibrated(chance: f32, kept: f64, promised: f64) -> f64 {
    let scale = (kept + CALIBRATION_PRIOR) / (promised + CALIBRATION_PRIOR);
    (f64::from(chance) * scale).clamp(0.0, 0.98)
}

/// The name of the history file of a model: its file name and vocabulary size, since the
/// token ids of one model mean nothing in another.
pub fn history_file_name(model: &Path, vocab_size: u32) -> String {
    let stem = model
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into());
    let stem: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("{stem}.v{vocab_size}.guesses")
}

/// The tokens and the answer scores of a history file. A file of the first version has no
/// scores: every answer starts at 0.
fn read_history(file: &Path) -> Option<(Vec<u32>, Vec<f32>)> {
    let mut bytes = Vec::new();
    std::fs::File::open(file)
        .ok()?
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() < 12 || &bytes[..4] != FILE_MAGIC {
        return None;
    }
    let word = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    let version = word(4)?;
    if version != 1 && version != FILE_VERSION {
        return None;
    }
    let count = word(8)? as usize;
    let end = 12usize.checked_add(count.checked_mul(4)?)?;
    let tokens: Vec<u32> = bytes
        .get(12..end)?
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("four bytes")))
        .collect();
    if version == 1 {
        return (bytes.len() == end).then_some((tokens, Vec::new()));
    }
    let answers = word(end)? as usize;
    let scores_end = end.checked_add(4)?.checked_add(answers.checked_mul(4)?)?;
    if bytes.len() != scores_end {
        return None;
    }
    let scores = bytes[end + 4..scores_end]
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four bytes")))
        .collect();
    Some((tokens, scores))
}

fn write_history(file: &Path, tokens: &[u32], scores: &[f32]) -> std::io::Result<()> {
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut bytes = Vec::with_capacity(16 + tokens.len() * 4 + scores.len() * 4);
    bytes.extend_from_slice(FILE_MAGIC);
    bytes.extend_from_slice(&FILE_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    bytes.extend_from_slice(&(scores.len() as u32).to_le_bytes());
    for score in scores {
        bytes.extend_from_slice(&score.to_le_bytes());
    }
    let partial = file.with_extension("guesses.partial");
    {
        let mut out = std::fs::File::create(&partial)?;
        out.write_all(&bytes)?;
        out.sync_all()?;
    }
    std::fs::rename(&partial, file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn the_head_sends_as_many_guesses_as_pay_on_the_ring() {
        let mut tuning = GuessTuning::default();
        // a slow link: every guess makes the pass 40% longer
        for _ in 0..20 {
            tuning.record_pass(0, 500.0);
            tuning.record_pass(1, 700.0);
            tuning.record_pass(2, 900.0);
            tuning.record_pass(3, 1100.0);
        }
        // sure guesses pay all the way, unsure ones not at all
        assert_eq!(tuning.best_count_for(&[0.95, 0.95, 0.95], 3), 3);
        assert_eq!(tuning.best_count_for(&[0.3, 0.3, 0.3], 3), 0);
        // one sure guess, then two unsure ones
        assert_eq!(tuning.best_count_for(&[0.9, 0.2, 0.2], 3), 1);
        // the limit holds
        assert_eq!(tuning.best_count_for(&[0.95, 0.95, 0.95], 2), 2);
        // a head that keeps half of what it promises gets half the chance
        for _ in 0..50 {
            tuning.record_head(2.0, 1);
        }
        assert!((tuning.head_chance(0.8) - 0.4).abs() < 0.05);
    }

    #[test]
    fn one_very_slow_pass_does_not_stop_the_guesses() {
        let mut tuning = GuessTuning::default();
        for _ in 0..20 {
            tuning.record_pass(0, 420.0);
        }
        for _ in 0..5 {
            tuning.record_pass(1, 450.0);
        }
        // the first pass with many guesses met nodes still reading their weights
        tuning.record_pass(8, 9000.0);
        tuning.record_pass(4, 855.0);
        let four = tuning.pass_ms(4).unwrap();
        assert!(
            four < 1500.0,
            "a pass with 4 guesses is taken to cost {four} ms"
        );
    }

    #[test]
    fn the_request_text_gives_what_followed_the_last_tokens() {
        // "... 7 8 9 10 11 ... 7 8 9" -> 10 11
        let text = [1, 7, 8, 9, 10, 11, 12, 2, 3, 7, 8, 9];
        assert_eq!(lookup_in_text(&text, 2), Some(vec![10, 11]));
        assert_eq!(
            lookup_in_text(&text, 10),
            Some(vec![10, 11, 12, 2, 3, 7, 8, 9])
        );
    }

    #[test]
    fn two_tokens_are_tried_when_three_are_not_found() {
        let text = [5, 8, 9, 4, 1, 8, 9];
        assert_eq!(lookup_in_text(&text, 3), Some(vec![4, 1, 8]));
    }

    #[test]
    fn one_token_alone_is_no_guess() {
        assert_eq!(lookup_in_text(&[4, 9, 5, 6, 9], 3), None);
        assert_eq!(lookup_in_text(&[1, 2], 3), None);
        assert_eq!(lookup_in_text(&[1, 2, 3, 1, 2, 3], 0), None);
    }

    #[test]
    fn the_most_recent_place_wins_in_the_request() {
        let text = [7, 8, 9, 1, 0, 7, 8, 9, 2, 0, 7, 8, 9];
        assert_eq!(lookup_in_text(&text, 1), Some(vec![2]));
    }

    /// Writes `answer` after `prompt` the way the ring does: a pass sends the guesses, keeps
    /// those that match and adds one token of the answer after them. Returns the passes.
    fn passes_to_write(prompt: &[u32], answer: &[u32], near: bool) -> usize {
        let mut text = prompt.to_vec();
        let mut lookup = TextLookup::new();
        let (mut written, mut passes) = (0, 0);
        while written < answer.len() {
            let guesses = if near {
                lookup.propose(&text, 4)
            } else {
                lookup_in_text(&text, 4)
            }
            .unwrap_or_default();
            // the guesses the model agrees with, and the token it chooses after them
            let right = guesses
                .iter()
                .zip(&answer[written..])
                .take_while(|(guess, token)| guess == token)
                .count();
            let added = (right + 1).min(answer.len() - written);
            text.extend_from_slice(&answer[written..written + added]);
            written += added;
            lookup.advance(added);
            passes += 1;
        }
        passes
    }

    #[test]
    fn a_copy_goes_on_after_a_corrected_word() {
        // the prompt asks to correct a text; the answer is the text with two words changed
        let mut prompt: Vec<u32> = vec![900, 901, 902];
        let original: Vec<u32> = (1..=30).collect();
        prompt.extend(&original);
        prompt.extend([903, 904]);
        let mut answer = original.clone();
        answer[8] = 500;
        answer[19] = 501;
        let plain = passes_to_write(&prompt, &answer, false);
        let near = passes_to_write(&prompt, &answer, true);
        assert!(near < plain, "near {near}, plain {plain}");
        eprintln!("passes: near {near}, plain {plain}");
    }

    #[test]
    fn the_near_lookup_needs_a_copy_to_follow() {
        let mut lookup = TextLookup::new();
        // nothing was copied yet: the last token alone is no guess
        assert_eq!(lookup.propose(&[4, 9, 5, 6, 9], 3), None);
    }

    #[test]
    fn the_history_guesses_an_answer_seen_before() {
        let mut history = GuessHistory::new(1000);
        // the chat template ends every prompt the same way
        let lead = [100, 101, 102];
        history.add(&[50, 60, 100, 101, 102], &[10, 11, 12, 13]);
        assert_eq!(
            history.propose(&[9, 100, 101, 102], 3),
            Some(vec![10, 11, 12])
        );
        assert_eq!(
            history.propose(&[100, 101, 102, 10, 11], 9),
            Some(vec![12, 13])
        );
        // no guess runs past the end of an answer
        assert_eq!(history.propose(&[11, 12, 13], 4), None);
        history.add(&lead, &[20, 21]);
        assert_eq!(history.len(), 5 + 4 + 1 + 3 + 2 + 1);
    }

    #[test]
    fn the_longest_run_seen_before_wins_over_more_places() {
        let mut history = GuessHistory::new(1000);
        // the same question asked again gets its own answer, not the most common one
        history.add(&[7, 8, 9, 100, 101, 102], &[1, 2, 3]);
        for question in 0..5u32 {
            history.add(&[50 + question, 60, 100, 101, 102], &[4, 5, 6]);
        }
        assert_eq!(history.propose(&[100, 101, 102], 2), Some(vec![4, 5]));
        assert_eq!(
            history.propose(&[3, 7, 8, 9, 100, 101, 102], 2),
            Some(vec![1, 2])
        );
    }

    #[test]
    fn the_chances_fall_where_the_versions_of_an_answer_part() {
        let mut history = GuessHistory::new(1000);
        let lead = [100, 101, 102];
        history.add(&lead, &[1, 2, 3, 4, 5]);
        history.add(&lead, &[1, 2, 3, 9, 9]);
        let guess = history.propose_from(&lead, 5).unwrap();
        // both agree on three tokens, then only one goes on
        assert_eq!(guess.tokens.len(), 5);
        assert!(guess.chances[0] > 0.6 && guess.chances[1] > 0.75 && guess.chances[2] > 0.75);
        assert!(guess.chances[3] < 0.5);
        // a long run seen in one place is surer than a short one
        let mut long = GuessHistory::new(1000);
        let answer: Vec<u32> = (1..40).collect();
        long.add(&[], &answer);
        let short = long.propose_from(&answer[..3], 2).unwrap();
        let far = long.propose_from(&answer[..25], 2).unwrap();
        assert!(far.chances[0] > short.chances[0]);
    }

    #[test]
    fn a_version_that_missed_gives_way_to_another() {
        let mut history = GuessHistory::new(1000);
        let lead = [100, 101, 102];
        history.add(&lead, &[1, 2, 3]);
        history.add(&lead, &[7, 8, 9]);
        let first = history.propose_from(&lead, 2).unwrap();
        assert_eq!(first.tokens, vec![7, 8]);
        let misses = HashMap::from([(first.answer, 1)]);
        let other = history.propose_avoiding(&lead, 2, &misses).unwrap();
        assert_eq!(other.tokens, vec![1, 2]);
    }

    #[test]
    fn a_large_history_sorts_its_places_on_another_thread() {
        let mut history = GuessHistory::new(1 << 22);
        let mut seed = 11u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as u32 % 5000
        };
        let mut answers = Vec::new();
        while history.len() < SORT_IN_PLACE * 2 {
            let answer: Vec<u32> = (0..200).map(|_| next()).collect();
            history.add(&[], &answer);
            answers.push(answer);
        }
        // the answers added while the places are sorted are found too
        let late: Vec<u32> = (0..200).map(|_| 6000 + next()).collect();
        history.add(&[], &late);
        assert_eq!(history.propose(&late[..20], 3), Some(late[20..23].to_vec()));
        history.finish_sorting();
        assert!(history.sorted_end > SORT_IN_PLACE);
        for answer in answers.iter().step_by(97) {
            assert_eq!(
                history.propose(&answer[..30], 4),
                Some(answer[30..34].to_vec())
            );
        }
        assert_eq!(history.propose(&late[..20], 3), Some(late[20..23].to_vec()));
    }

    #[test]
    fn the_continuation_most_answers_share_wins() {
        let mut history = GuessHistory::new(1000);
        let lead = [100, 101, 102];
        history.add(&lead, &[1, 2, 3]);
        history.add(&lead, &[1, 2, 3]);
        history.add(&lead, &[7, 8, 9]);
        assert_eq!(history.propose(&lead, 2), Some(vec![1, 2]));
        history.add(&lead, &[7, 8, 9]);
        // two against two: the most recent
        assert_eq!(history.propose(&lead, 2), Some(vec![7, 8]));
    }

    #[test]
    fn the_history_drops_its_oldest_answers_past_the_limit() {
        let mut history = GuessHistory::new(40);
        for answer in 0..20u32 {
            history.add(&[], &[1000 + answer, 1, 2, 3, 4]);
        }
        assert!(history.len() <= 40);
        // the first answers are gone, the last one is still there
        assert_eq!(history.propose(&[1000, 1, 2], 1), None);
        assert_eq!(history.propose(&[1019, 1, 2], 2), Some(vec![3, 4]));
    }

    #[test]
    fn the_history_keeps_the_answers_that_serve_past_the_limit() {
        let mut history = GuessHistory::new(60);
        // an old answer that keeps saving tokens
        history.add(&[], &[500, 1, 2, 3, 4]);
        let useful = history.propose_from(&[500, 1, 2], 2).unwrap();
        history.credit(useful.answer, 2);
        history.credit(useful.answer, 2);
        for answer in 0..30u32 {
            history.add(&[], &[1000 + answer, 1, 2, 3, 4]);
        }
        assert!(history.len() <= 60);
        // the useful one stayed while newer unused ones went
        assert_eq!(history.propose(&[500, 1, 2], 2), Some(vec![3, 4]));
        assert_eq!(history.propose(&[1000, 1, 2], 1), None);
        assert_eq!(history.propose(&[1029, 1, 2], 2), Some(vec![3, 4]));
    }

    #[test]
    fn a_repeated_answer_is_kept_once_and_weighs_more() {
        let mut history = GuessHistory::new(1000);
        let lead = [100, 101, 102];
        history.add(&lead, &[1, 2, 3]);
        let size = history.len();
        history.add(&lead, &[1, 2, 3]);
        assert_eq!(history.len(), size);
        history.add(&lead, &[7, 8, 9]);
        // the repeated answer weighs two against one, though it is older
        assert_eq!(history.propose(&lead, 2), Some(vec![1, 2]));
    }

    #[test]
    fn the_scores_come_back_from_the_file() {
        let dir = std::env::temp_dir().join(format!("bitty-scores-{}", std::process::id()));
        let file = dir.join("model.v8.guesses");
        let mut history = GuessHistory::open(&file);
        let lead = [100, 101, 102];
        history.add(&lead, &[1, 2, 3]);
        history.add(&lead, &[7, 8, 9]);
        let first = history.propose_from(&[100, 101, 102, 1], 2).unwrap();
        history.credit(first.answer, 5);
        history.save().unwrap();
        // the older answer wins only by its score
        let again = GuessHistory::open(&file);
        assert_eq!(again.propose(&lead, 2), Some(vec![1, 2]));
        // a file of the first version still opens, every score 0: the newest wins
        let mut old = Vec::new();
        old.extend_from_slice(b"BGHC");
        old.extend_from_slice(&1u32.to_le_bytes());
        let tokens = [
            100u32, 101, 102, 1, 2, 3, BOUNDARY, 100, 101, 102, 7, 8, 9, BOUNDARY,
        ];
        old.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        for token in tokens {
            old.extend_from_slice(&token.to_le_bytes());
        }
        std::fs::write(&file, &old).unwrap();
        assert_eq!(
            GuessHistory::open(&file).propose(&lead, 2),
            Some(vec![7, 8])
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_history_comes_back_from_its_file() {
        let dir = std::env::temp_dir().join(format!("bitty-guesses-{}", std::process::id()));
        let file = dir.join("model.v8.guesses");
        let mut history = GuessHistory::open(&file);
        assert!(history.is_empty());
        history.add(&[100, 101, 102], &[10, 11, 12]);
        history.save().unwrap();
        let again = GuessHistory::open(&file);
        assert_eq!(again.propose(&[100, 101, 102], 2), Some(vec![10, 11]));
        // a broken file is an empty history, not an error
        std::fs::write(&file, b"BGHC broken").unwrap();
        assert!(GuessHistory::open(&file).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn many_guesses_go_out_when_they_are_right_and_passes_are_cheap() {
        let mut tuning = GuessTuning::default();
        tuning.follow_plan("a");
        tuning.record_pass(0, 800.0);
        tuning.record_pass(4, 900.0);
        // right nine times in ten: the longest pass gives the most
        assert_eq!(tuning.best_count(0.9, 8), 8);
        // right one time in fifty: a guess is not worth its cost
        assert_eq!(tuning.best_count(0.02, 8), 0);
    }

    #[test]
    fn the_line_through_the_passes_with_guesses_has_its_own_fixed_cost() {
        // a pass with any guess costs a step more than one without
        let mut tuning = GuessTuning::default();
        tuning.record_pass(0, 600.0);
        for _ in 0..4 {
            tuning.record_pass(2, 1400.0);
            tuning.record_pass(6, 1800.0);
        }
        assert_eq!(tuning.pass_ms(0), Some(600.0));
        assert!((tuning.pass_ms(4).unwrap() - 1600.0).abs() < 1e-6);
        assert!((tuning.pass_ms(1).unwrap() - 1300.0).abs() < 1e-6);
        // the step is not worth it when guesses are right half of the time
        assert_eq!(tuning.best_count(0.5, 8), 0);
        // it is when they are nearly always right
        assert!(tuning.best_count(0.98, 8) >= 6);
    }

    #[test]
    fn one_slow_pass_does_not_decide() {
        let mut tuning = GuessTuning::default();
        tuning.record_pass(0, 600.0);
        for _ in 0..8 {
            tuning.record_pass(4, 1000.0);
            tuning.record_pass(7, 1300.0);
        }
        // a single pass of 8 that met a slow relay
        tuning.record_pass(8, 5400.0);
        let eight = tuning.pass_ms(8).unwrap();
        assert!(eight < 2000.0, "{eight}");
    }

    #[test]
    fn one_timed_size_is_enough_to_start() {
        let mut tuning = GuessTuning::default();
        assert_eq!(tuning.pass_ms(3), None);
        // with nothing timed, the assumed cost decides: long passes, guesses being right
        assert!(tuning.best_count(0.9, 8) >= 5);
        tuning.record_pass(0, 1000.0);
        assert!((tuning.pass_ms(5).unwrap() - 2000.0).abs() < 1e-6);
        tuning.record_pass(5, 1500.0);
        assert!((tuning.pass_ms(5).unwrap() - 1500.0).abs() < 1e-6);
        assert!((tuning.pass_ms(1).unwrap() - 1100.0).abs() < 1e-6);
    }

    #[test]
    fn a_new_plan_forgets_the_times() {
        let mut tuning = GuessTuning::default();
        tuning.follow_plan("a");
        tuning.record_pass(2, 500.0);
        tuning.follow_plan("a");
        assert_eq!(tuning.pass_ms(2), Some(500.0));
        tuning.follow_plan("b");
        assert_eq!(tuning.pass_ms(2), None);
    }

    #[test]
    fn the_chance_follows_the_request_and_starts_from_the_earlier_ones() {
        let mut tuning = GuessTuning::default();
        let fresh = RequestGuesses::default();
        assert!((tuning.chance(fresh) - FIRST_CHANCE).abs() < 1e-9);
        for _ in 0..50 {
            tuning.record_outcome(4, 0);
        }
        // earlier requests guessed badly: a new one starts low
        assert!(tuning.chance(fresh) < 0.1);
        // and climbs as its own guesses are right
        let mut request = RequestGuesses::default();
        for _ in 0..10 {
            request.record(8, 8);
        }
        assert!(tuning.chance(request) > 0.9);
    }

    #[test]
    fn the_mode_is_read_from_the_setting() {
        assert_eq!(parse_mode(None), GuessCacheMode::All);
        assert_eq!(parse_mode(Some("off")), GuessCacheMode::Off);
        assert_eq!(parse_mode(Some(" Request ")), GuessCacheMode::Request);
    }

    #[test]
    fn the_file_name_is_safe() {
        let name = history_file_name(Path::new("/m/Qwen3.5 35B?.gguf"), 248320);
        assert_eq!(name, "Qwen3.5_35B_.v248320.guesses");
    }

    /// The slow way: every place where the key appears, and what followed it.
    fn slow_lookup(text: &[u32], count: usize) -> Option<Vec<u32>> {
        for length in (SHORTEST_MATCH..=LONGEST_MATCH).rev() {
            if text.len() <= length {
                continue;
            }
            let key = &text[text.len() - length..];
            let mut best = None;
            for start in 0..text.len() - length {
                if &text[start..start + length] == key {
                    best = Some(start);
                }
            }
            if let Some(start) = best {
                let from = start + length;
                let end = (from + count).min(text.len());
                if from < end {
                    return Some(text[from..end].to_vec());
                }
            }
        }
        None
    }

    proptest! {
        #[test]
        fn lookup_matches_a_slow_search(text in proptest::collection::vec(0u32..6, 0..60), count in 0usize..6) {
            prop_assert_eq!(lookup_in_text(&text, count), slow_lookup(&text, count));
        }

        #[test]
        fn a_history_guess_follows_its_key_somewhere(
            answers in proptest::collection::vec(proptest::collection::vec(0u32..5, 1..20), 1..12),
            text in proptest::collection::vec(0u32..5, 3..10),
        ) {
            let mut history = GuessHistory::new(10_000);
            for answer in &answers {
                history.add(&[], answer);
            }
            // the longest end of the text that some answer holds with a token after it
            let holds = |run: &[u32]| answers.iter().any(|answer| {
                answer.len() > run.len() && answer[..answer.len() - 1].windows(run.len()).any(|w| w == run)
            });
            let longest = (3..=text.len().min(HISTORY_RUN - 1))
                .rev()
                .find(|length| holds(&text[text.len() - length..]));
            let guess = history.propose(&text, 4);
            prop_assert_eq!(guess.is_some(), longest.is_some());
            if let (Some(guess), Some(longest)) = (guess, longest) {
                // that run followed by the guess appears whole inside one answer
                let key = &text[text.len() - longest..];
                let wanted: Vec<u32> = key.iter().chain(&guess).copied().collect();
                prop_assert!(answers.iter().any(|answer| answer.windows(wanted.len()).any(|w| w == wanted.as_slice())));
            }
        }
    }
}
