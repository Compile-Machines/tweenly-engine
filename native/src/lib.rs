//! The math of Tweenly, written by hand: no OpenCV and no trained model.
//!
//!     simd.rs      eight pixels at a time
//!     image.rs     pictures, filters and the image pyramid
//!     flow.rs      where does everything move? Coarse-to-fine Lucas-Kanade
//!     between.rs   what is hidden, where everything is at time t, and drawing the new frame
//!     engine.rs    puts it together: two frames in, the frames between them out
//!
//! A flow F_a→b(x) means "the pixel at x in frame a is at x + F_a→b(x) in frame b".

pub mod between;
pub mod engine;
pub mod flow;
pub mod image;
pub mod simd;

mod python;
