//! Recognises titles of the original Xbox and the Xbox 360 and says what they are: title ID, name,
//! version. Only the plain headers are read. Nothing is decrypted, and no key is here.
//!
//! No dependency on Windows or on the rest of UCL, so the tests run on any system.

mod bytes;
pub mod xbe;
pub mod xex;
