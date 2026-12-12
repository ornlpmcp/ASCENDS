// Shared JS helpers

/**
 * Loading overlay — shown when a slow form is submitted.
 *
 * Usage: add data-loading="true" (with optional data-loading-msg="...")
 * to any <form> that triggers a long-running server operation.
 */
(function () {
  "use strict";

  function showOverlay(msg) {
    var el = document.getElementById("loading-overlay");
    if (!el) return;
    var textEl = el.querySelector(".loading-msg");
    if (textEl) textEl.textContent = msg || "Working…";
    el.setAttribute("aria-hidden", "false");
    el.classList.add("active");
  }

  function hideOverlay() {
    var el = document.getElementById("loading-overlay");
    if (!el) return;
    el.setAttribute("aria-hidden", "true");
    el.classList.remove("active");
  }

  document.addEventListener("DOMContentLoaded", function () {
    // Ask before destructive submits: <form data-confirm="Question?">.
    // (Inline onsubmit handlers are blocked by the page's Content-Security-Policy.)
    document.querySelectorAll("form[data-confirm]").forEach(function (form) {
      form.addEventListener("submit", function (e) {
        if (!window.confirm(form.getAttribute("data-confirm"))) e.preventDefault();
      });
    });

    // Attach submit handlers to all slow forms
    document.querySelectorAll("form[data-loading]").forEach(function (form) {
      form.addEventListener("submit", function () {
        var msg = form.getAttribute("data-loading-msg") || "Working…";
        showOverlay(msg);
      });
    });

    // htmx swaps part of the page instead of navigating: hide the overlay
    // when its request ends (success or error).
    document.body.addEventListener("htmx:afterRequest", hideOverlay);
    document.body.addEventListener("htmx:sendError", hideOverlay);

    // Hide overlay on back-navigation (page restored from bfcache)
    window.addEventListener("pageshow", function (e) {
      if (e.persisted) hideOverlay();
    });
  });
})();
