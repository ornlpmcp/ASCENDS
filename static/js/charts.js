// Interactive charts (Plotly), drawn from JSON in a data-json attribute.
// (Not <script type="application/json">: htmx drops script tags from swapped content.)
//
// Markup:
//   <figure class="plot-box">
//     <div class="js-chart" data-chart="parity" data-json='{...}'></div>
//     <img class="chart-fallback" src="...png">   <!-- shown if Plotly is unavailable -->
//   </figure>
//
// Charts render on page load and after every htmx swap.
(function () {
  "use strict";

  var COLOR = {
    train: "rgba(100, 116, 139, 0.55)",
    test: "#2563eb",
    guide: "#9ca3af",
    bar: "#0f766e",
    baseline: "#b45309",
    up: "#047857",
    down: "#b91c1c",
    mixed: "#b45309",
    flat: "#9ca3af"
  };

  var CONFIG = {
    displaylogo: false,
    responsive: true,
    modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"]
  };

  // Plotly's default 450 px fills most of a laptop screen; scale with the window.
  function chartHeight() {
    return Math.round(Math.max(300, Math.min(450, window.innerHeight * 0.5)));
  }

  function layout(title, xTitle, yTitle, extra) {
    var out = {
      height: chartHeight(),
      title: { text: title, font: { size: 14 }, x: 0.01, xanchor: "left", y: 0.98, yanchor: "top" },
      margin: { l: 64, r: 16, t: 56, b: 56 },
      xaxis: { title: { text: xTitle }, zeroline: false, automargin: true },
      yaxis: { title: { text: yTitle }, zeroline: false, automargin: true },
      hovermode: "closest",
      legend: { orientation: "h", x: 1, xanchor: "right", y: 1.01, yanchor: "bottom", bgcolor: "rgba(255,255,255,0)" },
      font: { family: "ui-sans-serif, system-ui, sans-serif", size: 12, color: "#1f2937" },
      paper_bgcolor: "#fff",
      plot_bgcolor: "#fff"
    };
    Object.keys(extra || {}).forEach(function (k) { out[k] = extra[k]; });
    return out;
  }

  function range(values) {
    var lo = Math.min.apply(null, values);
    var hi = Math.max.apply(null, values);
    var pad = (hi - lo) * 0.03 || 1;
    return [lo - pad, hi + pad];
  }

  var BUILD = {
    // Actual vs. predicted, with the "perfect prediction" diagonal.
    parity: function (d) {
      var all = d.train.actual.concat(d.test.actual, d.train.pred, d.test.pred);
      var r = range(all);
      function trace(set, name, color, symbol) {
        return {
          type: "scatter", mode: "markers", name: name,
          x: set.actual, y: set.pred, customdata: set.row,
          marker: { color: color, size: name === "Test" ? 8 : 6, symbol: symbol },
          hovertemplate: "<b>" + name + "</b> · data row %{customdata}<br>actual %{x:.4g}<br>predicted %{y:.4g}<extra></extra>"
        };
      }
      return {
        traces: [
          { type: "scatter", mode: "lines", x: r, y: r, name: "Perfect prediction", hoverinfo: "skip",
            line: { color: COLOR.guide, dash: "dash", width: 1 } },
          trace(d.train, "Train", COLOR.train, "circle"),
          trace(d.test, "Test", COLOR.test, "x")
        ],
        layout: layout("Actual vs. predicted " + d.target, "Actual " + d.target, "Predicted " + d.target,
          { xaxis: { title: { text: "Actual " + d.target }, range: r, zeroline: false },
            yaxis: { title: { text: "Predicted " + d.target }, range: r, zeroline: false, scaleanchor: "x" } })
      };
    },

    // Residual = actual − predicted, against the prediction.
    residual: function (d) {
      function trace(set, name, color, symbol) {
        var res = set.actual.map(function (a, i) { return a - set.pred[i]; });
        return {
          type: "scatter", mode: "markers", name: name,
          x: set.pred, y: res, customdata: set.row,
          marker: { color: color, size: name === "Test" ? 8 : 6, symbol: symbol },
          hovertemplate: "<b>" + name + "</b> · data row %{customdata}<br>predicted %{x:.4g}<br>actual − predicted %{y:.4g}<extra></extra>"
        };
      }
      return {
        traces: [trace(d.train, "Train", COLOR.train, "circle"), trace(d.test, "Test", COLOR.test, "x")],
        layout: layout("Residuals", "Predicted " + d.target, "Actual − predicted",
          { shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0,
                       line: { color: COLOR.guide, dash: "dash", width: 1 } }] })
      };
    },

    // Explore: one input against the target.
    scatter: function (d) {
      return {
        traces: [{
          type: "scatter", mode: "markers", x: d.x, y: d.y, customdata: d.row,
          marker: { color: COLOR.test, size: 7, opacity: 0.65 },
          hovertemplate: "data row %{customdata}<br>" + d.feature + " %{x:.4g}<br>" + d.target +
            (d.categorical ? " %{y}" : " %{y:.4g}") + "<extra></extra>"
        }],
        layout: layout(d.feature + " vs. " + d.target + " (" + d.x.length + " rows)", d.feature, d.target,
          d.categorical ? { yaxis: { title: { text: d.target }, type: "category" }, showlegend: false } : { showlegend: false })
      };
    },

    // Every lineup model on the same split, with CV spread and the baseline.
    compare: function (d) {
      var p = d.primary;
      var rows = d.rows.filter(function (r) { return !r.error; }).slice().reverse();
      var name = p === "r2" ? "R²" : "F1";
      var base = d.baseline[p];
      return {
        traces: [{
          type: "bar", orientation: "h",
          y: rows.map(function (r) { return r.label; }),
          x: rows.map(function (r) { return r[p]; }),
          error_x: { type: "data", array: rows.map(function (r) { return r.cv_std || 0; }), color: "#374151" },
          marker: { color: rows.map(function (r) { return r.model === d.current ? COLOR.test : COLOR.bar; }) },
          customdata: rows.map(function (r) { return [r.cv_mean == null ? "—" : r.cv_mean.toFixed(3), r.seconds.toFixed(1)]; }),
          hovertemplate: "<b>%{y}</b><br>test " + name + " %{x:.3f}<br>CV %{customdata[0]}<br>%{customdata[1]} s<extra></extra>"
        }],
        layout: layout("Same rows, same split: test " + name, "Test " + name + " (bars: ± CV spread)", "", {
          showlegend: false,
          margin: { l: 150, r: 16, t: 40, b: 56 },
          shapes: base == null ? [] : [{ type: "line", yref: "paper", y0: 0, y1: 1, x0: base, x1: base,
                                         line: { color: COLOR.baseline, dash: "dash", width: 1.5 } }],
          annotations: base == null ? [] : [{ x: base, y: 1, yref: "paper", text: "baseline", showarrow: false,
                                              font: { color: COLOR.baseline, size: 11 }, yanchor: "bottom" }]
        })
      };
    },

    // Advanced mode: mean training and validation loss of the ensemble.
    loss: function (d) {
      var x = d.train.map(function (_, i) { return i + 1; });
      var traces = [{ type: "scatter", mode: "lines", name: "Training loss", x: x, y: d.train,
                      line: { color: COLOR.test }, hovertemplate: "epoch %{x}<br>training loss %{y:.4g}<extra></extra>" }];
      if (d.val && d.val.length) {
        traces.push({ type: "scatter", mode: "lines", name: "Validation loss", x: x, y: d.val,
                      line: { color: COLOR.baseline }, hovertemplate: "epoch %{x}<br>validation loss %{y:.4g}<extra></extra>" });
      }
      return {
        traces: traces,
        layout: layout("Loss while training (average over " + d.members + " networks)", "Epoch", "Loss (log scale)",
          { yaxis: { title: { text: "Loss (log scale)" }, type: "log" } })
      };
    },

    // Plan next: every candidate by prediction and uncertainty.
    candidates: function (d) {
      function pick(keep) {
        var idx = d.row.map(function (_, i) { return i; }).filter(keep);
        return {
          x: idx.map(function (i) { return d.pred[i]; }),
          y: idx.map(function (i) { return d.std[i]; }),
          customdata: idx.map(function (i) { return [d.row[i], d.balance[i]]; })
        };
      }
      var hover = "data row %{customdata[0]} · balance rank %{customdata[1]}<br>predicted %{x:.4g}<br>± %{y:.3g}<extra></extra>";
      var groups = [
        { name: "Top 3 (balance)", keep: function (i) { return d.balance[i] <= 3; }, color: COLOR.baseline, size: 12, symbol: "star" },
        { name: "Outside training range", keep: function (i) { return d.balance[i] > 3 && d.outside[i]; }, color: COLOR.down, size: 8, symbol: "x" },
        { name: "Other candidates", keep: function (i) { return d.balance[i] > 3 && !d.outside[i]; }, color: COLOR.test, size: 7, symbol: "circle" }
      ];
      return {
        traces: groups.map(function (g) {
          var p = pick(g.keep);
          return { type: "scatter", mode: "markers", name: g.name, x: p.x, y: p.y, customdata: p.customdata,
                   marker: { color: g.color, size: g.size, symbol: g.symbol, opacity: 0.85 }, hovertemplate: hover };
        }).filter(function (t) { return t.x.length; }),
        layout: layout("Candidates: prediction vs. uncertainty", "Predicted " + d.target, "Uncertainty (± std)",
          d.goal === "min" ? { xaxis: { title: { text: "Predicted " + d.target + " (lower is better)" }, autorange: "reversed" } } : {})
      };
    },

    // Feature importance coloured by the direction of the effect.
    importance: function (d) {
      var rows = d.slice().reverse();
      return {
        traces: [{
          type: "bar", orientation: "h",
          y: rows.map(function (r) { return r.feature; }),
          x: rows.map(function (r) { return r.importance; }),
          marker: { color: rows.map(function (r) { return COLOR[r.direction] || COLOR.flat; }) },
          customdata: rows.map(function (r) { return r.direction_text || ""; }),
          hovertemplate: "<b>%{y}</b> importance %{x:.3g}<br>%{customdata}<extra></extra>"
        }],
        layout: layout("Importance · green: higher value raises the prediction · red: lowers it · amber: not one-way",
          "Importance", "", { showlegend: false, margin: { l: 120, r: 16, t: 40, b: 48 } })
      };
    }
  };

  function plot(el, kind, data) {
    if (!window.Plotly || !BUILD[kind]) return Promise.resolve(false);
    var spec = BUILD[kind](data);
    return window.Plotly.newPlot(el, spec.traces, spec.layout, CONFIG).then(function () {
      el.classList.add("chart-done");
      var fig = el.closest("figure");
      if (fig) fig.classList.add("chart-ready");
      return true;
    });
  }

  function render(root) {
    (root || document).querySelectorAll(".js-chart[data-json]:not(.chart-done)").forEach(function (el) {
      try {
        plot(el, el.getAttribute("data-chart"), JSON.parse(el.getAttribute("data-json")));
      } catch (err) {
        // Keep the PNG fallback visible.
        if (window.console) console.warn("Chart failed", err);
      }
    });
  }

  window.ascendsCharts = { plot: plot, render: render };
  document.addEventListener("DOMContentLoaded", function () { render(document); });
  // outerHTML swaps may report the replaced element as the target, so scan the
  // whole page; charts already drawn are skipped.
  document.addEventListener("htmx:afterSettle", function () { render(document); });
})();
