const el = id => document.getElementById(id);
const result = el("result");
const buttons = document.querySelectorAll("button");
buttons.forEach(b => b.disabled = true);
const model = await fetch("./model.json").then(r => {
  if (!r.ok) throw Error("Model unavailable");
  return r.json();
}).catch(() => {
  result.textContent = "Could not load the model. Check your connection and reload.";
});
if (model) {
  buttons.forEach(b => b.disabled = false);
  result.textContent = "";
  setup(model);
}

function setup(model) {
  const input = el("example");
  input.oninput = () => result.textContent = "";
  el("clear").onclick = () => { input.value = ""; input.oninput(); };
  el("sample").onclick = () => { input.value = "Demo-Blue-42"; el("run").click(); };
  el("run").onclick = () => {
    const s = input.value;
    if (!/^[ -~]{1,128}$/.test(s)) {
      result.textContent = "Use printable ASCII characters in your example.";
      return;
    }
    const count = re => (s.match(re) || []).length;
    const x = [s.length, count(/[a-z]/g), count(/[A-Z]/g), count(/[0-9]/g),
      count(/[^A-Za-z0-9]/g), new Set(s).size];
    const scores = model.weights.map((row, i) => row.reduce((z,v,j) => z+v*x[j], model.bias[i]));
    const name = ["Weak", "Medium", "Strong"][scores.indexOf(Math.max(...scores))];
    result.textContent = "Dataset label · " + name + " · " + x[0] + " characters";
  };
}
