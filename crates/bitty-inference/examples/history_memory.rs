//! How much memory the answer history takes: fills it with made-up answers and reads the
//! resident size of the process. `cargo run --release --example history_memory -- 1000000`
use bitty_inference::GuessHistory;

#[cfg(target_os = "linux")]
extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

fn resident_mb() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|rest| rest.trim().split_whitespace().next()?.parse::<f64>().ok())
        .map_or(0.0, |kb| kb / 1024.0)
}

fn main() {
    let tokens: usize = std::env::args()
        .nth(1)
        .and_then(|arg| arg.parse().ok())
        .unwrap_or(1_000_000);
    let before = resident_mb();
    // a limit above what is added, so nothing is dropped
    let mut history = GuessHistory::new(tokens + 1000);
    let mut seed = 7u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // a vocabulary of 248k with the common tokens far more frequent, as in text
        let r = (seed >> 33) as f64 / (1u64 << 31) as f64;
        (r.powi(3) * 248_000.0) as u32
    };
    let lead = [151644u32, 77091, 198];
    while history.len() < tokens {
        let length = 100 + (next() as usize % 300);
        let answer: Vec<u32> = (0..length).map(|_| next()).collect();
        history.add(&lead, &answer);
    }
    let sorting = std::time::Instant::now();
    history.sort_all();
    let waited = sorting.elapsed();
    // memory freed by the sorts goes back to the system, so what stays is what is held
    #[cfg(target_os = "linux")]
    unsafe {
        malloc_trim(0);
    }
    let after = resident_mb();
    let text: Vec<u32> = (0..40).map(|_| next()).collect();
    let looking = std::time::Instant::now();
    let mut found = 0;
    for end in 3..=text.len() {
        found += history
            .propose(&text[..end], 4)
            .map_or(0, |guess| guess.len());
    }
    let looked = looking.elapsed() / (text.len() as u32 - 2);
    println!(
        "{} tokens: {:.0} MB held ({:.1} bytes a token; {:.0} MB more resident), {:.1} MB on disk; waited {:.2?} to sort them all, {:.1?} a guess ({found} tokens)",
        history.len(),
        history.held_bytes() as f64 / 1024.0 / 1024.0,
        history.held_bytes() as f64 / history.len() as f64,
        after - before,
        history.len() as f64 * 4.0 / 1024.0 / 1024.0,
        waited,
        looked
    );
}
