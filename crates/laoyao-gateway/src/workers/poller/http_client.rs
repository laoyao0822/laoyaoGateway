use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::state::InferLoadPayload;

const MAX_RESPONSE_BYTES: usize = 256 * 1024;

/// Normalize `host:port` (stripping optional `http://` prefix or trailing path).
fn parse_host_port(raw: &str) -> (&str, &str) {
    let stripped = raw.strip_prefix("http://").unwrap_or(raw);
    match stripped.find('/') {
        Some(idx) => {
            let path = &stripped[idx..];
            (&stripped[..idx], if path == "/" { "/load" } else { path })
        }
        None => (stripped, "/load"),
    }
}

/// Zero-extra-dependency async HTTP/1.1 `GET /load` client matching `laoyaoInfer` `MonitorHttpServer`.
pub async fn fetch_infer_load(
    metrics_addr: &str,
    timeout: Duration,
) -> Result<InferLoadPayload, String> {
    let (host_port, path) = parse_host_port(metrics_addr);
    let fut = async move {
        let mut stream = TcpStream::connect(host_port)
            .await
            .map_err(|e| format!("connect {host_port} failed: {e}"))?;
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .await
            .map_err(|e| format!("write request failed: {e}"))?;

        let mut buf = Vec::with_capacity(2048);
        let mut tmp = [0u8; 2048];
        let mut header_end: Option<usize> = None;
        let mut content_length: Option<usize> = None;

        loop {
            let n = stream
                .read(&mut tmp)
                .await
                .map_err(|e| format!("read response failed: {e}"))?;
            if n == 0 {
                break;
            }
            if buf.len() + n > MAX_RESPONSE_BYTES {
                return Err("monitor /load response exceeded 256 KiB limit".into());
            }
            buf.extend_from_slice(&tmp[..n]);

            if header_end.is_none() {
                if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                    header_end = Some(pos + 4);
                    content_length = parse_content_length(&buf[..pos]);
                }
            }
            if let (Some(h_end), Some(cl)) = (header_end, content_length) {
                if buf.len() >= h_end + cl {
                    break;
                }
            }
        }

        let h_end = header_end.ok_or_else(|| "malformed HTTP response (missing headers)".to_string())?;
        let header_str = std::str::from_utf8(&buf[..h_end - 4])
            .map_err(|_| "non-UTF8 HTTP response headers".to_string())?;
        let status_line = header_str.lines().next().unwrap_or("");
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        if status_code != 200 {
            return Err(format!("unexpected HTTP status {status_code} from {host_port}{path}"));
        }

        let body_end = content_length
            .map(|cl| (h_end + cl).min(buf.len()))
            .unwrap_or(buf.len());
        let body = &buf[h_end..body_end];
        serde_json::from_slice::<InferLoadPayload>(body)
            .map_err(|e| format!("invalid /load JSON from {host_port}{path}: {e}"))
    };

    tokio::time::timeout(timeout, fut)
        .await
        .map_err(|_| format!("GET /load timeout after {}ms on {metrics_addr}", timeout.as_millis()))?
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_content_length(header_bytes: &[u8]) -> Option<usize> {
    let text = std::str::from_utf8(header_bytes).ok()?;
    for line in text.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                return v.trim().parse::<usize>().ok();
            }
        }
    }
    None
}
