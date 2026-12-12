// Explore: show the selected input against the target.
(function () {
  "use strict";
  var select = document.getElementById("scatter-feature");
  var img = document.getElementById("scatter-img");
  if (!select || !img) return;
  function update() {
    var params = new URLSearchParams({ ws_id: select.dataset.ws, feature: select.value });
    img.src = "/correlation/scatter.png?" + params.toString();
  }
  select.addEventListener("change", update);
  update();
})();
