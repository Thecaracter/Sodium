// Android service bridge (v0.17.0-android.2): title observer
// for unread counts on service pages. Runs as an
// initialization script on the single Android webview (same
// call as the back button — see lib.rs).
//
// Guards mirror the back button: never runs on Sodium's own
// UI (tauri.localhost / tauri: scheme) or non-http(s) pages;
// idempotent. Init scripts on Android fire via onPageStarted,
// not guaranteed before page scripts, so the title is read
// immediately on run AND observed afterwards — never assume
// document-start.
//
// The page is untrusted input on the Rust side: the count is
// clamped, the URL must match the active service, and nothing
// from here ever reaches an eval.
(function () {
  var h = location.hostname, p = location.protocol, href = location.href;
  if (p !== "http:" && p !== "https:") return;
  if (h === "tauri.localhost" || p === "tauri:" ||
      href.indexOf("http://tauri.localhost") === 0 ||
      href.indexOf("https://tauri.localhost") === 0 ||
      href.indexOf("tauri://localhost") === 0) return;
  if (window.__sodiumBridgeAndroid) return;
  window.__sodiumBridgeAndroid = true;

  // Same "(n)" rule as Rust's parse_unread: first (n) in the
  // first 40 title chars, capped at 999 (so a year like
  // "(2024)" reads as 0).
  function parseUnread(t) {
    var m = /\((\d{1,3})\)/.exec((t || "").slice(0, 40));
    if (!m) return 0;
    var n = parseInt(m[1], 10);
    return n > 999 ? 0 : n;
  }

  var lastCount = -1;
  function report(force) {
    var count = parseUnread(document.title);
    if (!force && count === lastCount) return;
    lastCount = count;
    try {
      if (window.__TAURI__ && window.__TAURI__.core && window.__TAURI__.core.invoke) {
        window.__TAURI__.core.invoke("report_unread", {
          count: count,
          url: location.href,
          visible: !document.hidden,
        }).catch(function () {});
      }
    } catch (e) {}
  }

  // Read now (the script may run after the page already set
  // its title) and on every later title change. One observer
  // on <head> covers both text changes and <title> element
  // replacement; same-count repeats are dropped above, so a
  // chatty page cannot spam the invoke channel.
  report(true);
  try {
    var target = document.head || document.documentElement;
    new MutationObserver(function () { report(false); }).observe(target, {
      childList: true,
      characterData: true,
      subtree: true,
    });
  } catch (e) {}
  // Visibility flips report the current count too, so Rust's
  // foreground flag stays current even when the count itself
  // did not change.
  document.addEventListener("visibilitychange", function () { report(true); });
})();
