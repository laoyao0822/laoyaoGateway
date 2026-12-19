use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::middleware::Next;
use axum::response::Response;
use subtle::ConstantTimeEq;

use crate::execution::ingress::sse::error_into_response;
use crate::protocol::internal::GatewayError;

/// Explicit API key verifier for `/v1/*` routes (no multi-tenancy).
#[derive(Debug, Clone)]
pub struct ApiKeyAuth {
    enabled: bool,
    keys: Vec<String>,
}

impl ApiKeyAuth {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            keys: Vec::new(),
        }
    }

    pub fn from_keys(keys: Vec<String>) -> Self {
        Self {
            enabled: true,
            keys,
        }
    }

    pub fn verify(&self, provided: Option<&str>) -> bool {
        if !self.enabled {
            return true;
        }
        let Some(token) = provided else {
            return false;
        };
        let token_bytes = token.as_bytes();
        let mut matched = false;
        for valid in &self.keys {
            let valid_bytes = valid.as_bytes();
            if valid_bytes.len() == token_bytes.len()
                && bool::from(valid_bytes.ct_eq(token_bytes))
            {
                matched = true;
            }
        }
        matched
    }
}

pub async fn api_key_middleware(
    State(auth): State<Arc<ApiKeyAuth>>,
    req: Request,
    next: Next,
) -> Response {
    let bearer = req
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| {
            let (scheme, token) = s.split_once(' ')?;
            scheme.eq_ignore_ascii_case("bearer").then_some(token)
        });

    if !auth.verify(bearer) {
        return error_into_response(GatewayError::Unauthorized(
            "invalid or missing API key".into(),
        ));
    }

    next.run(req).await
}
