#![cfg(feature = "t-core-host")]
use super::*;

fn base64_decode(input: &str) -> Vec<u8> {
    let val = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some((b - b'A') as u32),
            b'a'..=b'z' => Some((b - b'a' + 26) as u32),
            b'0'..=b'9' => Some((b - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let bytes = input.as_bytes();
    assert_eq!(bytes.len() % 4, 0);
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0]).unwrap();
        let b = val(chunk[1]).unwrap();
        out.push(((a << 2) | (b >> 4)) as u8);
        if chunk[2] != b'=' {
            let c = val(chunk[2]).unwrap();
            out.push((((b & 0x0F) << 4) | (c >> 2)) as u8);
            if chunk[3] != b'=' {
                let d = val(chunk[3]).unwrap();
                out.push((((c & 0x03) << 6) | d) as u8);
            }
        }
    }
    out
}

#[test]
fn base64_matches_rfc4648_vectors() {
    for (plain, encoded) in [
        (&b""[..], ""),
        (b"f", "Zg=="),
        (b"fo", "Zm8="),
        (b"foo", "Zm9v"),
        (b"foob", "Zm9vYg=="),
        (b"fooba", "Zm9vYmE="),
        (b"foobar", "Zm9vYmFy"),
    ] {
        assert_eq!(base64_encode(plain), encoded);
        assert_eq!(base64_decode(encoded), plain);
    }
}

#[test]
fn canonical_url_extracts_path_and_query() {
    assert_eq!(canonical_path_and_query("https://userstats.xboxlive.com/batch?a=1#frag"), "/batch?a=1");
    assert_eq!(canonical_path_and_query("wss://rta.xboxlive.com/connect"), "/connect");
    assert_eq!(canonical_path_and_query("https://example.invalid"), "/");
    assert_eq!(canonical_path_and_query("https://example.invalid?k=v"), "/?k=v");
}

#[test]
fn canonical_payload_caps_body_at_8192_bytes() {
    let big = vec![b'x'; MAX_SIGNED_BODY_BYTES + 256];
    let p = canonical_payload(0x1122_3344_5566_7788, "post", "https://h/p?q=1", "XBL3.0 x=a;b", &big);
    let prefix = [0, 0, 0, 1, 0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0];
    assert!(p.starts_with(&prefix));
    let meta = b"POST\0/p?q=1\0XBL3.0 x=a;b\0";
    assert_eq!(&p[prefix.len()..prefix.len() + meta.len()], meta);
    let body_part = &p[prefix.len() + meta.len()..];
    assert_eq!(body_part.len(), MAX_SIGNED_BODY_BYTES + 1);
    assert!(body_part[..MAX_SIGNED_BODY_BYTES].iter().all(|&b| b == b'x'));
    assert_eq!(body_part[MAX_SIGNED_BODY_BYTES], 0);
}

#[test]
fn signature_header_verifies_with_ephemeral_p256_key() {
    let ts = 0x01DB_1234_5678_9ABCu64;
    let auth = offline_token();
    let encoded = sign_request_at(ts, "POST", "https://social.xboxlive.com/users/me/people", &auth, b"{\"ok\":true}").unwrap();
    let raw = base64_decode(&encoded);
    assert_eq!(raw.len(), 76);
    assert_eq!(&raw[0..4], &XSTS_SIG_VERSION.to_be_bytes());
    assert_eq!(&raw[4..12], &ts.to_be_bytes());

    // Verify the raw 64-byte P-256 signature against the exact SHA-256 digest of the payload.
    let s = signer().unwrap();
    let payload = canonical_payload(ts, "POST", "https://social.xboxlive.com/users/me/people", &auth, b"{\"ok\":true}");
    let mut digest = [0u8; 32];
    unsafe {
        assert!(
            BCryptHash(
                s.sha256_alg as *mut c_void,
                std::ptr::null(),
                0,
                payload.as_ptr(),
                payload.len() as u32,
                digest.as_mut_ptr(),
                32,
            ) >= 0
        );
        let st = BCryptVerifySignature(
            s.ecdsa_key as *mut c_void,
            std::ptr::null(),
            digest.as_ptr(),
            32,
            raw[12..].as_ptr(),
            64,
            0,
        );
        assert!(st >= 0, "BCryptVerifySignature failed: {st:#x}");
    }
}
