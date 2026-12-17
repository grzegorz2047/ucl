#![cfg(feature = "t-d3d12x-real")]
use super::*;
use std::sync::Arc;

mod barriers;
mod bound_views;
mod depth_uav_retention;
mod draw_state;
mod generations;
mod deferred_dispatches;
mod queries;
mod recorded_writes;
mod recording;
mod splits;
mod submissions;
mod wait_cells;
mod wait_cycles;
