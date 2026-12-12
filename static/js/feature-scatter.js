// Explore: show the selected input against the target.
// Interactive (Plotly) when available, PNG otherwise.
(function () {
  "use strict";
  var select = document.getElementById("scatter-feature");
  var img = document.getElementById("scatter-img");
  var chart = document.getElementById("scatter-chart");
  if (!select || !img) return;

  function params() {
    return new URLSearchParams({ ws_id: select.dataset.ws, feature: select.value }).toString();
  }
  function showPng() {
    img.src = "/correlation/scatter.png?" + params();
  }
  function update() {
    if (!window.ascendsCharts || !window.Plotly || !chart) { showPng(); return; }
    fetch("/correlation/scatter.json?" + params())
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(function (data) {
        chart.classList.remove("chart-done");
        return window.ascendsCharts.plot(chart, "scatter", data);
      })
      .then(function (ok) { if (!ok) showPng(); })
      .catch(showPng);
  }
  select.addEventListener("change", update);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", update);
  else update();
})();
