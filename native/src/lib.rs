//! The math of Tweenly, written by hand: no OpenCV and no trained model.
//!
//!     simd.rs      eight pixels at a time
//!     image.rs     pictures, filters and the image pyramid
//!     flow.rs      where does everything move? Coarse-to-fine Lucas-Kanade
//!     between.rs   what is hidden, where everything is at time t, and drawing the new frame
//!     engine.rs    puts it together: two frames in, the frames between them out
//!     gpu.rs       the same on a graphics card
//!
//! A flow F_a→b(x) means "the pixel at x in frame a is at x + F_a→b(x) in frame b".

// Every unsafe function here has the same rule, written at `Simd` in simd.rs
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

pub mod between;
pub mod engine;
pub mod flow;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod image;
pub mod simd;

mod python;
