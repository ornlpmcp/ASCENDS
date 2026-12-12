// Keep the Train model list in step with the selected task and show
// a one-line "when to use" note for the chosen model.
(function () {
  var select = document.getElementById("train-model");
  var note = document.getElementById("model-note");
  if (!select) return;
  var form = select.form;
  var radios = form ? form.querySelectorAll('input[name="task"]') : [];
  var advanced = document.getElementById("advanced-mode");
  var nnSettings = document.getElementById("nn-settings");
  var STORE = "ascends.advanced";
  if (advanced && !advanced.checked) {
    try { advanced.checked = window.localStorage.getItem(STORE) === "1"; } catch (e) { /* private mode */ }
  }

  function currentTask() {
    for (var i = 0; i < radios.length; i++) {
      if (radios[i].checked) return radios[i].value;
    }
    return "r";
  }

  function refreshNote() {
    if (!note) return;
    var opt = select.options[select.selectedIndex];
    note.textContent = opt ? opt.getAttribute("data-note") || "" : "";
  }

  function applyTask() {
    var task = currentTask();
    var firstAllowed = null;
    for (var i = 0; i < select.options.length; i++) {
      var opt = select.options[i];
      var allowed = (opt.getAttribute("data-tasks") || "").split(" ").indexOf(task) !== -1 &&
        (!opt.hasAttribute("data-advanced") || (advanced && advanced.checked));
      opt.hidden = !allowed;
      opt.disabled = !allowed;
      opt.textContent = opt.getAttribute(task === "c" ? "data-label-c" : "data-label-r");
      if (allowed && firstAllowed === null) firstAllowed = opt;
    }
    var selected = select.options[select.selectedIndex];
    if ((!selected || selected.disabled) && firstAllowed) firstAllowed.selected = true;
    refreshNote();
  }

  function refreshSettings() {
    if (nnSettings) nnSettings.hidden = select.value !== "nn";
  }

  for (var i = 0; i < radios.length; i++) radios[i].addEventListener("change", applyTask);
  select.addEventListener("change", function () { refreshNote(); refreshSettings(); });
  if (advanced) {
    advanced.addEventListener("change", function () {
      try { window.localStorage.setItem(STORE, advanced.checked ? "1" : "0"); } catch (e) { /* private mode */ }
      applyTask();
      refreshSettings();
    });
  }
  applyTask();
  refreshSettings();
})();
