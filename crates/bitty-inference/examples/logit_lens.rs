//! How often the state after a layer already names the token the whole model chooses: the
//! state goes through the final norm and the head as it is (the logit lens), and the best token
//! is compared with the one of the whole model, for every token of a text.
//!
//! `cargo run --release --example logit_lens -- ENGINE MODEL TEXT_FILE 20,27,31,35`
use bitty_inference::stage_process::{StageOutput, StageProcess, StageProcessConfig};
use std::path::PathBuf;

const PIECE: usize = 256;

fn config(engine: &PathBuf, model: &PathBuf, start: u32, end: u32) -> StageProcessConfig {
    StageProcessConfig {
        engine: engine.clone(),
        model: model.clone(),
        start_layer: start,
        end_layer_exclusive: end,
        threads: 0,
        gpu_layers: 0,
        cpu_moe: None,
        context: 8192,
        sessions: 1,
        top_logits: 64,
        rollback: 0,
        round_f16: true,
        mtp: false,
        no_head: false,
    }
}

fn rows(output: StageOutput) -> Vec<Vec<(u32, f32)>> {
    match output {
        StageOutput::TopLogitRows(payload) => {
            bitty_inference::sampling::decode_top_logit_rows(&payload).expect("rows")
        }
        other => panic!("expected rows, got {:?}", std::mem::discriminant(&other)),
    }
}

/// The best token and its probability among the best logits.
fn best(row: &[(u32, f32)]) -> (u32, f32) {
    let top = row.iter().map(|(_, logit)| *logit).fold(f32::MIN, f32::max);
    let sum: f32 = row.iter().map(|(_, logit)| (logit - top).exp()).sum();
    let (token, logit) = row
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .copied()
        .unwrap();
    (token, (logit - top).exp() / sum)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let engine = PathBuf::from(&args[1]);
    let model = PathBuf::from(&args[2]);
    let text = std::fs::read_to_string(&args[3]).expect("text");
    let cuts: Vec<u32> = args[4].split(',').map(|cut| cut.parse().unwrap()).collect();
    let layers: u32 = args.get(5).map_or(40, |value| value.parse().unwrap());

    let mut vocab = StageProcess::spawn_vocab(&engine, &model).expect("vocab");
    let tokens = vocab.tokenize(&text, true).expect("tokens");
    drop(vocab);
    eprintln!("{} tokens", tokens.len());

    for cut in cuts {
        let mut first = StageProcess::spawn(&config(&engine, &model, 0, cut)).expect("first");
        let mut rest = StageProcess::spawn(&config(&engine, &model, cut, layers)).expect("rest");
        let mut lens = StageProcess::spawn(&config(&engine, &model, layers, layers)).expect("lens");
        let (mut same, mut in_top5, mut total) = (0usize, 0usize, 0usize);
        // by the lens's own confidence: [rows, same]
        let bands = [0.5f32, 0.7, 0.8, 0.9, 0.95];
        let mut by_band = vec![[0usize; 2]; bands.len()];
        let started = std::time::Instant::now();
        for (index, piece) in tokens.chunks(PIECE).enumerate() {
            let position = (index * PIECE) as u32;
            let hidden = match first
                .decode_tokens(1, position, piece, true)
                .expect("first decode")
            {
                StageOutput::Hidden(values) => values,
                _ => panic!("the first stage gave no hidden state"),
            };
            let bytes: Vec<u8> = hidden
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let whole = rows(
                rest.decode_hidden(1, position, piece.len() as u32, &bytes, true)
                    .expect("rest"),
            );
            let early = rows(
                lens.decode_hidden(1, position, piece.len() as u32, &bytes, true)
                    .expect("lens"),
            );
            for (whole, early) in whole.iter().zip(&early) {
                let (wanted, _) = best(whole);
                let (guess, probability) = best(early);
                total += 1;
                if guess == wanted {
                    same += 1;
                }
                let mut sorted = early.clone();
                sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                if sorted.iter().take(5).any(|(token, _)| *token == wanted) {
                    in_top5 += 1;
                }
                for (band, floor) in bands.iter().enumerate() {
                    if probability >= *floor {
                        by_band[band][0] += 1;
                        if guess == wanted {
                            by_band[band][1] += 1;
                        }
                    }
                }
            }
        }
        let share = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
        println!(
            "layer {cut}: the lens names the model's token {:.0}% of the time, in its best five {:.0}% ({} tokens, {:.0?})",
            share(same, total),
            share(in_top5, total),
            total,
            started.elapsed()
        );
        for (band, floor) in bands.iter().enumerate() {
            println!(
                "    when it is at least {:.0}% sure ({:.0}% of the tokens): right {:.0}%",
                floor * 100.0,
                share(by_band[band][0], total),
                share(by_band[band][1], by_band[band][0])
            );
        }
    }
}
