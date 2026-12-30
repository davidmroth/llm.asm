//! Lets polling clients skip the download when a snapshot has not changed.

use axum::{
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Serialize;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Sends `payload` as JSON, or an empty 304 when the client already holds it.
pub fn json_response(request: &HeaderMap, payload: &impl Serialize) -> Response {
    let body = match serde_json::to_vec(payload) {
        Ok(body) => body,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("could not encode dashboard data: {err}"),
            )
                .into_response();
        }
    };
    let tag = entity_tag(&body);
    let unchanged = holds_tag(request, &tag);
    let mut response = if unchanged {
        StatusCode::NOT_MODIFIED.into_response()
    } else {
        ([(header::CONTENT_TYPE, "application/json")], body).into_response()
    };
    let headers = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    if let Ok(value) = HeaderValue::from_str(&tag) {
        headers.insert(header::ETAG, value);
    }
    response
}

/// Weak, because the same snapshot may travel compressed or plain.
fn entity_tag(body: &[u8]) -> String {
    let mut hasher = DefaultHasher::new();
    body.hash(&mut hasher);
    format!("W/\"{:016x}-{:x}\"", hasher.finish(), body.len())
}

fn holds_tag(request: &HeaderMap, tag: &str) -> bool {
    request
        .get_all(header::IF_NONE_MATCH)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .any(|candidate| candidate.trim() == tag)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conditional(tag: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(header::IF_NONE_MATCH, HeaderValue::from_str(tag).unwrap());
        headers
    }

    fn issued_tag(payload: &str) -> String {
        json_response(&HeaderMap::new(), &payload).headers()[header::ETAG]
            .to_str()
            .unwrap()
            .to_owned()
    }

    #[test]
    fn it_sends_the_body_when_no_tag_is_offered() {
        let response = json_response(&HeaderMap::new(), &"a");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
    }

    #[test]
    fn it_omits_the_body_when_the_client_holds_the_same_snapshot() {
        let response = json_response(&conditional(&issued_tag("a")), &"a");
        assert_eq!(response.status(), StatusCode::NOT_MODIFIED);
    }

    #[test]
    fn it_sends_the_body_when_the_snapshot_changed() {
        let response = json_response(&conditional(&issued_tag("a")), &"b");
        assert_eq!(response.status(), StatusCode::OK);
    }
}
