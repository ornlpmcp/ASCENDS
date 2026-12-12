// Missions: remember ticked steps per mission (in this browser only) and
// mark finished missions on the Missions page.
(function () {
  "use strict";
  function key(id) { return "ascends.mission." + id; }
  function load(id) {
    try { return JSON.parse(window.localStorage.getItem(key(id)) || "[]"); } catch (e) { return []; }
  }
  function save(id, done) {
    try { window.localStorage.setItem(key(id), JSON.stringify(done)); } catch (e) { /* private mode */ }
  }

  document.querySelectorAll(".mission-panel").forEach(function (panel) {
    var id = panel.getAttribute("data-mission");
    var boxes = panel.querySelectorAll("input[data-step]");
    var done = load(id);
    boxes.forEach(function (box) {
      box.checked = done.indexOf(Number(box.getAttribute("data-step"))) !== -1;
      box.addEventListener("change", function () {
        var now = [];
        boxes.forEach(function (b) { if (b.checked) now.push(Number(b.getAttribute("data-step"))); });
        if (now.length === boxes.length) now.push("complete");
        save(id, now);
      });
    });
  });

  document.querySelectorAll(".mission-card").forEach(function (card) {
    if (load(card.getAttribute("data-mission")).indexOf("complete") !== -1) {
      var tag = card.querySelector(".mission-done-tag");
      if (tag) tag.hidden = false;
      card.classList.add("is-done");
    }
  });
})();
