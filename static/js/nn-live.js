// Advanced mode: while the neural-network ensemble trains, poll its loss
// and draw it inside the loading overlay so learners can watch it fall
// (and the validation loss turn up when the networks start to overfit).
(function () {
  "use strict";
  var form = document.querySelector('form[action="/train/run"]');
  if (!form) return;
  var timer = null;

  function stop() {
    if (timer) window.clearInterval(timer);
    timer = null;
    var box = document.getElementById("loading-live");
    if (box) { box.hidden = true; if (window.Plotly) window.Plotly.purge(box); }
  }

  function poll(wsId, box, msg) {
    fetch("/train/progress?ws_id=" + encodeURIComponent(wsId), { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (p) {
        if (p.stage === "cv") { msg.textContent = "Cross-validating the ensemble on the training rows…"; return; }
        if (p.stage !== "fit" || !p.train) return;
        msg.textContent = "Training network " + (p.member + 1) + " of " + p.members +
          " · epoch " + (p.epoch + 1) + " of " + p.epochs;
        if (!window.Plotly) return;
        box.hidden = false;
        var x = p.train.map(function (_, i) { return i + 1; });
        var traces = [{ x: x, y: p.train, name: "Training loss", mode: "lines", line: { color: "#2563eb" } }];
        if (p.val && p.val.some(function (v) { return v !== null; })) {
          traces.push({ x: x, y: p.val, name: "Validation loss", mode: "lines", line: { color: "#b45309" } });
        }
        window.Plotly.react(box, traces, {
          margin: { l: 48, r: 8, t: 8, b: 36 }, height: 220, width: 380,
          xaxis: { title: { text: "Epoch" }, range: [1, p.epochs] },
          yaxis: { title: { text: "Loss" }, type: "log" },
          legend: { orientation: "h", y: 1.15 }, showlegend: true
        }, { displayModeBar: false, staticPlot: true });
      })
      .catch(function () { /* keep polling */ });
  }

  form.addEventListener("submit", function () {
    var model = form.querySelector('[name="model"]');
    var ws = form.querySelector('[name="ws_id"]');
    var box = document.getElementById("loading-live");
    var msg = document.querySelector("#loading-overlay .loading-msg");
    if (!model || model.value !== "nn" || !ws || !box || !msg) return;
    stop();
    timer = window.setInterval(function () { poll(ws.value, box, msg); }, 500);
  });
  document.body.addEventListener("htmx:afterRequest", stop);
  document.body.addEventListener("htmx:sendError", stop);
})();
