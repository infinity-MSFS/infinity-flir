// Copyright (c) 2026 Infinity Simulations LLC.
// SPDX-License-Identifier: MIT

//! Row-parallel loops on a small persistent pool of std threads (no
//! thread-pool dependency).
//!
//! Every per-pixel stage of the develop is independent per row, so a frame
//! is split into one band of rows per thread. The pool is made once, on
//! first use, and its threads sleep between frames.
//!
//! It replaced a scoped spawn per call (Dec 2026). A develop makes about a
//! dozen parallel calls, so at 16 threads that was some 200 thread creations
//! a frame, which on Windows cost more than the pixels did and took every
//! core the sim wanted at 60 frames a second.
//!
//! The pool is deliberately small ([`MAX_THREADS`]): the develop runs beside
//! a flight simulator, and past a few threads the stages are bound by
//! memory, not cores.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

/// Below this many values the work runs on the calling thread.
const MIN_PARALLEL: usize = 64 * 1024;
/// Most threads a call is split across, the caller included.
pub const MAX_THREADS: usize = 6;

type Job = Box<dyn FnOnce() + Send + 'static>;

struct Pool {
    queue: Mutex<VecDeque<Job>>,
    ready: Condvar,
    /// Threads a call is split across: the workers and the caller.
    threads: usize,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Pool {
    fn pop(&self) -> Option<Job> {
        lock(&self.queue).pop_front()
    }

    fn work(&self) {
        loop {
            let job = {
                let mut q = lock(&self.queue);
                loop {
                    if let Some(job) = q.pop_front() {
                        break job;
                    }
                    q = self
                        .ready
                        .wait(q)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            };
            job();
        }
    }
}

/// Half the logical cores (the physical ones, on a machine with SMT), at
/// most [`MAX_THREADS`].
fn pool() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let wanted = (cores / 2).clamp(1, MAX_THREADS);
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            queue: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            threads: wanted,
        }));
        // The caller is one of the threads. A worker that fails to start is
        // only a slower frame: the caller runs what nobody takes.
        for i in 1..wanted {
            let _ = std::thread::Builder::new()
                .name(format!("flir-par-{i}"))
                .spawn(move || pool.work());
        }
        pool
    })
}

/// Counts a call's queued jobs down to zero.
struct Latch {
    left: Mutex<usize>,
    done: Condvar,
    panicked: AtomicBool,
}

/// Blocks, when dropped, until every job of the call has finished: what
/// makes lending the jobs the caller's borrows sound, on every way out of
/// [`scope`] including a panic.
struct Wait<'a> {
    pool: &'static Pool,
    latch: &'a Latch,
}

impl Drop for Wait<'_> {
    fn drop(&mut self) {
        // Help first: run whatever is queued (this call's jobs or another's),
        // so a pool with no workers still finishes.
        while *lock(&self.latch.left) > 0 {
            match self.pool.pop() {
                Some(job) => job(),
                None => break,
            }
        }
        let mut left = lock(&self.latch.left);
        while *left > 0 {
            left = self
                .latch
                .done
                .wait(left)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Runs `jobs` on the pool and `local` on this thread, returning when all
/// have finished. A panic in any of them is re-raised here.
fn scope<'a>(jobs: Vec<Box<dyn FnOnce() + Send + 'a>>, local: impl FnOnce()) {
    if jobs.is_empty() {
        local();
        return;
    }
    let pool = pool();
    let latch = Arc::new(Latch {
        left: Mutex::new(jobs.len()),
        done: Condvar::new(),
        panicked: AtomicBool::new(false),
    });
    {
        let wait = Wait {
            pool,
            latch: &latch,
        };
        {
            let mut q = lock(&pool.queue);
            for job in jobs {
                let latch = Arc::clone(&latch);
                let run = move || {
                    if catch_unwind(AssertUnwindSafe(job)).is_err() {
                        latch.panicked.store(true, Ordering::Relaxed);
                    }
                    *lock(&latch.left) -= 1;
                    latch.done.notify_all();
                };
                let run: Box<dyn FnOnce() + Send + 'a> = Box::new(run);
                // SAFETY: only the lifetime changes. The job borrows data
                // that lives for `'a`, which outlasts this call, and `wait`
                // (made before anything is queued) does not let this
                // function return or unwind until the job has run: its drop
                // blocks until the latch, which every queued job counts down
                // exactly once whether it returns or panics, reaches zero.
                let run: Job =
                    unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'a>, Job>(run) };
                q.push_back(run);
            }
        }
        pool.ready.notify_all();
        local();
        drop(wait);
    }
    if latch.panicked.load(Ordering::Relaxed) {
        resume_unwind(Box::new("a flir-par job panicked"));
    }
}

/// How many bands `len` values in `rows` rows are split into.
fn split(len: usize, rows: usize) -> usize {
    if len < MIN_PARALLEL {
        1
    } else {
        pool().threads.min(rows.max(1))
    }
}

/// Calls `f(first_row, band)` for consecutive bands of whole `row_len`-long
/// rows of `out`, one band per thread, returning each band's result in
/// order. For a pass that writes rows and reduces what it wrote (a
/// histogram) at once.
pub fn row_bands<T, R, F>(out: &mut [T], row_len: usize, f: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(usize, &mut [T]) -> R + Sync,
{
    if row_len == 0 || out.is_empty() {
        return Vec::new();
    }
    let n_rows = out.len() / row_len;
    let threads = split(out.len(), n_rows);
    if threads <= 1 {
        return vec![f(0, out)];
    }
    let band_rows = n_rows.div_ceil(threads);
    let mut results: Vec<Option<R>> = Vec::new();
    results.resize_with(out.len().div_ceil(band_rows * row_len), || None);
    let f = &f;
    let mut bands = out
        .chunks_mut(band_rows * row_len)
        .zip(results.iter_mut())
        .enumerate();
    let first = bands.next();
    let jobs: Vec<Box<dyn FnOnce() + Send + '_>> = bands
        .map(|(b, (band, slot))| {
            Box::new(move || *slot = Some(f(b * band_rows, band))) as Box<dyn FnOnce() + Send + '_>
        })
        .collect();
    scope(jobs, || {
        if let Some((_, (band, slot))) = first {
            *slot = Some(f(0, band));
        }
    });
    results.into_iter().flatten().collect()
}

/// Calls `f(y, row)` for every `row_len`-long row of `out`, across threads.
/// Rows are visited in order within a band; bands run concurrently.
pub fn rows<T, F>(out: &mut [T], row_len: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    row_bands(out, row_len, |first, band| {
        for (i, row) in band.chunks_mut(row_len).enumerate() {
            f(first + i, row);
        }
    });
}

/// `f` over consecutive bands of `data`, one per thread, returning each
/// band's result in order. For reductions (histograms, min/max) that are
/// merged by the caller.
pub fn bands<T, R, F>(data: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&[T]) -> R + Sync,
{
    let threads = split(data.len(), data.len());
    if threads <= 1 {
        return vec![f(data)];
    }
    let band_len = data.len().div_ceil(threads);
    let mut results: Vec<Option<R>> = Vec::new();
    results.resize_with(data.len().div_ceil(band_len), || None);
    let f = &f;
    let mut parts = data.chunks(band_len).zip(results.iter_mut());
    let first = parts.next();
    let jobs: Vec<Box<dyn FnOnce() + Send + '_>> = parts
        .map(|(band, slot)| {
            Box::new(move || *slot = Some(f(band))) as Box<dyn FnOnce() + Send + '_>
        })
        .collect();
    scope(jobs, || {
        if let Some((band, slot)) = first {
            *slot = Some(f(band));
        }
    });
    results.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_is_visited_once_with_its_index() {
        for (w, h) in [(3, 5), (1000, 400), (512, 513)] {
            let mut v = vec![usize::MAX; w * h];
            rows(&mut v, w, |y, row| row.iter_mut().for_each(|p| *p = y));
            for (i, p) in v.iter().enumerate() {
                assert_eq!(*p, i / w);
            }
        }
    }

    #[test]
    fn bands_cover_the_data_in_order() {
        let data: Vec<u32> = (0..200_000).collect();
        let sums = bands(&data, |b| b.iter().map(|&v| u64::from(v)).sum::<u64>());
        assert_eq!(
            sums.iter().sum::<u64>(),
            data.iter().map(|&v| u64::from(v)).sum()
        );
        let firsts = bands(&data, |b| b[0]);
        assert!(firsts.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn row_bands_write_and_reduce_in_order() {
        let (w, h) = (700, 301);
        let mut v = vec![0u32; w * h];
        let firsts = row_bands(&mut v, w, |first, band| {
            for (i, row) in band.chunks_mut(w).enumerate() {
                row.fill((first + i) as u32);
            }
            (first, band.len() / w)
        });
        assert_eq!(firsts.iter().map(|b| b.1).sum::<usize>(), h);
        assert!(firsts.windows(2).all(|p| p[0].0 + p[0].1 == p[1].0));
        assert!(v.iter().enumerate().all(|(i, p)| *p as usize == i / w));
    }

    /// The pool is shared: calls from several threads at once must each get
    /// their own rows back, and one call after another reuses the workers.
    #[test]
    fn concurrent_and_repeated_calls_keep_their_own_work() {
        std::thread::scope(|s| {
            for t in 0..4usize {
                s.spawn(move || {
                    for round in 0..50usize {
                        let (w, h) = (400, 200 + t);
                        let mut v = vec![0usize; w * h];
                        rows(&mut v, w, |y, row| row.fill(y * 7 + t + round));
                        assert!(
                            v.iter()
                                .enumerate()
                                .all(|(i, p)| *p == (i / w) * 7 + t + round)
                        );
                    }
                });
            }
        });
    }

    /// A panicking band is re-raised on the caller, after every other band
    /// has finished with the borrowed rows, and the pool still works.
    #[test]
    fn a_panic_in_a_band_reaches_the_caller_and_the_pool_survives() {
        let (w, h) = (512, 512);
        let mut v = vec![0u8; w * h];
        let hit = catch_unwind(AssertUnwindSafe(|| {
            rows(&mut v, w, |y, row| {
                assert!(y != h - 1, "the last row fails");
                row.fill(1);
            });
        }));
        assert!(hit.is_err());
        let mut again = vec![0usize; w * h];
        rows(&mut again, w, |y, row| row.fill(y));
        assert!(again.iter().enumerate().all(|(i, p)| *p == i / w));
    }
}
