//! What each optimizer step trains on, as a pure function of the seed and the step (loki-tune's plan): epochs are
//! shuffled permutations of the kept examples, step s takes micro-steps s*batch .. s*batch+batch-1. A resumed run
//! therefore continues exactly where its checkpoint left off, and two runs with the same seed see the same data.
//! Also the learning-rate schedule and the fixed validation / preview subsets.
use crate::bwd_lora::Rng;
use serde::{Deserialize, Serialize};

/// The example a micro-step (step * batch + j) trains on.
pub fn item(seed: u64, micro: usize, n: usize) -> usize {
    let (epoch, pos) = (micro / n, micro % n);
    perm(seed, epoch, n)[pos]
}

/// Epoch `epoch`'s order of the n examples (Fisher-Yates on the splitmix64 stream of (seed, epoch)).
pub fn perm(seed: u64, epoch: usize, n: usize) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D).wrapping_add(epoch as u64).wrapping_add(0x7363_7269));
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        p.swap(i, j);
    }
    p
}

/// The examples of optimizer step `step` (0-based).
pub fn batch(seed: u64, step: usize, batch: usize, n: usize) -> Vec<usize> {
    // one permutation per epoch the batch touches (a batch may straddle epoch boundaries)
    let mut cache: Vec<(usize, Vec<usize>)> = Vec::new();
    (0..batch)
        .map(|j| {
            let micro = step * batch + j;
            let e = micro / n;
            if !cache.iter().any(|c| c.0 == e) {
                cache.push((e, perm(seed, e, n)));
            }
            cache.iter().find(|c| c.0 == e).unwrap().1[micro % n]
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Schedule {
    /// linear warmup, then a cosine decay to --min-lr (HF's "cosine")
    Cosine,
    /// linear warmup, then constant
    Constant,
    /// linear warmup, then a linear decay to --min-lr
    Linear,
}

/// Learning rate at optimizer step `step` (0-based) of `total`: linear warmup over `warmup` steps ((step+1)/warmup),
/// then the schedule, decaying to `base * min_ratio` at the last step.
pub fn lr(base: f32, step: usize, total: usize, warmup: usize, sched: Schedule, min_ratio: f32) -> f32 {
    if step < warmup {
        return base * (step + 1) as f32 / warmup as f32;
    }
    let span = total.saturating_sub(warmup).saturating_sub(1).max(1);
    let t = ((step - warmup) as f64 / span as f64).min(1.0);
    let f = match sched {
        Schedule::Constant => return base,
        Schedule::Cosine => 0.5 * (1.0 + (std::f64::consts::PI * t).cos()),
        Schedule::Linear => 1.0 - t,
    };
    let m = min_ratio as f64;
    (base as f64 * (m + (1.0 - m) * f)) as f32
}

/// Optimizer steps for `epochs` passes over n examples in batches of `batch`.
pub fn steps_for(epochs: f64, n: usize, batch: usize) -> usize {
    ((epochs * n as f64) / batch.max(1) as f64).ceil().max(1.0) as usize
}

/// `k` evenly spaced indices of 0..n (all of them when k == 0 or k >= n): the fixed validation / preview subsets.
pub fn spread(n: usize, k: usize) -> Vec<usize> {
    if k == 0 || k >= n {
        return (0..n).collect();
    }
    (0..k).map(|i| i * n / k).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epochs_visit_every_example_once() {
        for n in [1usize, 2, 7, 30] {
            for e in 0..3 {
                let mut v: Vec<usize> = (0..n).map(|p| item(5, e * n + p, n)).collect();
                v.sort();
                assert_eq!(v, (0..n).collect::<Vec<_>>());
            }
        }
        let a: Vec<usize> = (0..30).map(|p| item(5, p, 30)).collect();
        let b: Vec<usize> = (0..30).map(|p| item(5, 30 + p, 30)).collect();
        assert_ne!(a, b);
    }

    #[test]
    fn batch_matches_item() {
        for (n, bs) in [(30usize, 8usize), (7, 3), (5, 8), (16, 8)] {
            for s in 0..12 {
                let want: Vec<usize> = (0..bs).map(|j| item(3, s * bs + j, n)).collect();
                assert_eq!(batch(3, s, bs, n), want, "n {n} batch {bs} step {s}");
            }
        }
    }

    #[test]
    fn schedules() {
        assert_eq!(lr(1.0, 0, 100, 10, Schedule::Constant, 0.0), 0.1);
        assert_eq!(lr(1.0, 9, 100, 10, Schedule::Cosine, 0.0), 1.0);
        assert_eq!(lr(1.0, 10, 100, 10, Schedule::Cosine, 0.0), 1.0);
        assert!(lr(1.0, 99, 100, 10, Schedule::Cosine, 0.0).abs() < 1e-6);
        assert!((lr(1.0, 99, 100, 10, Schedule::Cosine, 0.1) - 0.1).abs() < 1e-6);
        assert!((lr(1.0, 99, 100, 10, Schedule::Linear, 0.0)).abs() < 1e-6);
        assert_eq!(lr(1.0, 50, 100, 10, Schedule::Constant, 0.0), 1.0);
        assert_eq!(steps_for(1.0, 6296, 8), 787);
        assert_eq!(steps_for(1.0, 6297, 8), 788);
        assert_eq!(spread(10, 3), vec![0, 3, 6]);
        assert_eq!(spread(3, 0), vec![0, 1, 2]);
    }
}
