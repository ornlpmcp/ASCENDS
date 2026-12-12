// Plan next: picking a saved model reloads the page so the candidate
// generator can show that model's input ranges.
(function () {
  "use strict";
  var select = document.getElementById("run_name");
  if (!select) return;
  select.addEventListener("change", function () {
    var file = document.getElementById("csvfile");
    if (file && file.files && file.files.length) return; // keep a chosen file
    window.location.href = "/predict" + (select.value ? "?run=" + encodeURIComponent(select.value) : "");
  });
  // The goal radios also drive the generator form.
  document.querySelectorAll('input[name="goal"][type="radio"]').forEach(function (radio) {
    radio.addEventListener("change", function () {
      var hidden = document.querySelector('.plan-generate input[name="goal"]');
      if (hidden) hidden.value = radio.value;
    });
  });
})();
