//! How the four residual streams of the state between stages could travel in fewer bytes:
//! the state after a cut is encoded in several ways, the rest of the model runs on each, and
//! its best token is compared with the one it chooses from the exact state.
//!
//! `cargo run --release --example stream_wire -- ENGINE MODEL TEXT_FILE CUT [STREAMS] [LAYERS]`
use bitty_inference::stage::{f32_to_bits, hidden_to_f32};
use bitty_inference::stage_process::{StageOutput, StageProcess, StageProcessConfig};
use bitty_protocol::ActivationDType;
use std::path::PathBuf;

const PIECE: usize = 256;

fn config(
    engine: &PathBuf,
    model: &PathBuf,
    start: u32,
    end: u32,
    sessions: u32,
) -> StageProcessConfig {
    StageProcessConfig {
        engine: engine.clone(),
        model: model.clone(),
        start_layer: start,
        end_layer_exclusive: end,
        threads: 0,
        gpu_layers: 0,
        cpu_moe: None,
        context: 8192,
        sessions,
        top_logits: 16,
        rollback: 0,
        round_f16: false,
        mtp: false,
        no_head: false,
    }
}

fn best_tokens(output: StageOutput) -> Vec<u32> {
    match output {
        StageOutput::TopLogitRows(payload) => {
            bitty_inference::sampling::decode_top_logit_rows(&payload)
                .expect("rows")
                .iter()
                .map(|row| {
                    row.iter()
                        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                        .unwrap()
                        .0
                })
                .collect()
        }
        _ => panic!("expected rows"),
    }
}

fn roundtrip(values: &[f32], bits: usize) -> Vec<f32> {
    let dtype = match bits {
        3 => ActivationDType::Q3,
        2 => ActivationDType::Q2,
        _ => unreachable!(),
    };
    let bytes = hidden_to_f32(dtype, &f32_to_bits(values, bits)).expect("decode");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Bytes per token of a block code with `bits` for `values` numbers.
fn bytes_for(values: usize, bits: usize) -> usize {
    f32_to_bits(&vec![0.0; values], bits).len()
}

struct Variant {
    name: &'static str,
    bytes: usize,
    encode: Box<dyn Fn(&[f32], usize, usize) -> Vec<f32>>,
}

/// One stream sent whole, the others as their difference from it, each with its own bits.
fn delta(
    rows: &[f32],
    width: usize,
    streams: usize,
    base_bits: usize,
    rest_bits: usize,
) -> Vec<f32> {
    let stream = width / streams;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows.chunks_exact(width) {
        let base = roundtrip(&row[..stream], base_bits);
        out.extend_from_slice(&base);
        for index in 1..streams {
            let part = &row[index * stream..(index + 1) * stream];
            let diff: Vec<f32> = part.iter().zip(&base).map(|(v, b)| v - b).collect();
            let diff = roundtrip(&diff, rest_bits);
            out.extend(diff.iter().zip(&base).map(|(d, b)| d + b));
        }
    }
    out
}

/// The mean of the streams, then each stream as its difference from the mean.
fn around_mean(
    rows: &[f32],
    width: usize,
    streams: usize,
    mean_bits: usize,
    rest_bits: usize,
) -> Vec<f32> {
    let stream = width / streams;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows.chunks_exact(width) {
        let mean: Vec<f32> = (0..stream)
            .map(|i| (0..streams).map(|s| row[s * stream + i]).sum::<f32>() / streams as f32)
            .collect();
        let mean = roundtrip(&mean, mean_bits);
        // the last difference follows from the others, so it is not sent
        let mut diffs: Vec<Vec<f32>> = (0..streams - 1)
            .map(|s| {
                let d: Vec<f32> = (0..stream).map(|i| row[s * stream + i] - mean[i]).collect();
                roundtrip(&d, rest_bits)
            })
            .collect();
        let last: Vec<f32> = (0..stream)
            .map(|i| -diffs.iter().map(|d| d[i]).sum::<f32>())
            .collect();
        diffs.push(last);
        for (s, d) in diffs.iter().enumerate() {
            let _ = s;
            out.extend(d.iter().zip(&mean).map(|(d, m)| d + m));
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let engine = PathBuf::from(&args[1]);
    let model = PathBuf::from(&args[2]);
    let text = std::fs::read_to_string(&args[3]).expect("text");
    let cut: u32 = args[4].parse().unwrap();
    let streams: usize = args.get(5).map_or(4, |v| v.parse().unwrap());
    let layers: u32 = args.get(6).map_or(40, |v| v.parse().unwrap());

    let mut vocab = StageProcess::spawn_vocab(&engine, &model).expect("vocab");
    let tokens = vocab.tokenize(&text, true).expect("tokens");
    drop(vocab);

    let variants: Vec<Variant> = vec![
        Variant {
            name: "q3 (today)",
            bytes: 0,
            encode: Box::new(|r, _, _| roundtrip(r, 3)),
        },
        Variant {
            name: "q2",
            bytes: 0,
            encode: Box::new(|r, _, _| roundtrip(r, 2)),
        },
        Variant {
            name: "first stream q3, differences q3",
            bytes: 0,
            encode: Box::new(|r, w, s| delta(r, w, s, 3, 3)),
        },
        Variant {
            name: "first stream q3, differences q2",
            bytes: 0,
            encode: Box::new(|r, w, s| delta(r, w, s, 3, 2)),
        },
        Variant {
            name: "mean q3, differences q3 (one less)",
            bytes: 0,
            encode: Box::new(|r, w, s| around_mean(r, w, s, 3, 3)),
        },
        Variant {
            name: "mean q3, differences q2 (one less)",
            bytes: 0,
            encode: Box::new(|r, w, s| around_mean(r, w, s, 3, 2)),
        },
    ];

    let mut first = StageProcess::spawn(&config(&engine, &model, 0, cut, 1)).expect("first");
    let sessions = variants.len() as u32 + 2;
    let mut rest =
        StageProcess::spawn(&config(&engine, &model, cut, layers, sessions)).expect("rest");
    let mut same = vec![0usize; variants.len()];
    let mut total = 0usize;
    let mut width = 0usize;
    // how alike the streams are: cosine of each stream with the first, and norms
    let mut cosines = vec![0f64; streams];
    let mut diff_norm = 0f64;
    let mut base_norm = 0f64;
    let mut sum_rows = 0usize;
    for (index, piece) in tokens.chunks(PIECE).enumerate() {
        let position = (index * PIECE) as u32;
        let hidden = match first
            .decode_tokens(1, position, piece, true)
            .expect("first")
        {
            StageOutput::Hidden(values) => values,
            _ => panic!("no hidden state"),
        };
        width = hidden.len() / piece.len();
        let stream = width / streams;
        for row in hidden.chunks_exact(width) {
            let base = &row[..stream];
            let bn: f64 = base.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
            base_norm += bn;
            for s in 0..streams {
                let part = &row[s * stream..(s + 1) * stream];
                let dot: f64 = part
                    .iter()
                    .zip(base)
                    .map(|(a, b)| *a as f64 * *b as f64)
                    .sum();
                let pn: f64 = part.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
                cosines[s] += dot / (pn * bn).max(1e-12);
                if s > 0 {
                    diff_norm += part
                        .iter()
                        .zip(base)
                        .map(|(a, b)| ((a - b) as f64).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        / (streams - 1) as f64;
                }
            }
            sum_rows += 1;
        }
        let bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        let n = piece.len() as u32;
        let wanted = best_tokens(
            rest.decode_hidden(1, position, n, &bytes(&hidden), true)
                .expect("exact"),
        );
        for (k, variant) in variants.iter().enumerate() {
            let coded = (variant.encode)(&hidden, width, streams);
            let got = best_tokens(
                rest.decode_hidden(k as u64 + 2, position, n, &bytes(&coded), true)
                    .expect("coded"),
            );
            same[k] += wanted.iter().zip(&got).filter(|(a, b)| a == b).count();
        }
        total += piece.len();
        eprintln!("{total} tokens");
    }
    let stream = width / streams;
    println!("cut at layer {cut}, {total} tokens, rows of {width} = {streams} streams of {stream}");
    println!(
        "streams against the first: cosine {}; a difference is {:.2} of the first stream's size",
        cosines
            .iter()
            .map(|c| format!("{:.3}", c / sum_rows as f64))
            .collect::<Vec<_>>()
            .join(" "),
        diff_norm / base_norm
    );
    let q3 = bytes_for(width, 3);
    for (k, variant) in variants.iter().enumerate() {
        let bytes = match k {
            0 => q3,
            1 => bytes_for(width, 2),
            2 | 4 => {
                let base = bytes_for(stream, 3);
                let rest = if k == 2 {
                    (streams - 1) * bytes_for(stream, 3)
                } else {
                    (streams - 1) * bytes_for(stream, 3)
                };
                if k == 4 {
                    base + (streams - 1) * bytes_for(stream, 3) - 0
                } else {
                    base + rest
                }
            }
            3 => bytes_for(stream, 3) + (streams - 1) * bytes_for(stream, 2),
            5 => bytes_for(stream, 3) + (streams - 1) * bytes_for(stream, 2),
            _ => variant.bytes,
        };
        println!(
            "{:<40} {:>5} bytes per token, same token as the exact state {:.1}%",
            variant.name,
            bytes,
            100.0 * same[k] as f64 / total.max(1) as f64
        );
    }
}
