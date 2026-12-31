const el = id => document.getElementById(id)
const result = el('result')
result.textContent = ''
let current
async function predict(input, format) {
  current?.abort()
  const signal = (current = new AbortController()).signal
  const timeout = setTimeout(() => {
    if (!signal.aborted) {
      current.abort()
      result.textContent = 'Request timed out. Please retry.'
    }
  }, 15000)
  result.textContent = 'Classifying…'
  try {
    const res = await fetch('/api/predict', {method:'POST', headers:{'Content-Type':'application/json'},body:JSON.stringify(input),signal})
    if (signal.aborted) return
    if (res.status === 422) { result.textContent = 'Check the input and try again.'; return }
    if (!res.ok) throw Error()
    const payload = await res.json()
    if (!signal.aborted) result.textContent = format(payload)
  } catch {
    if (!signal.aborted) result.textContent = 'Classifier unavailable. Please try again.'
  } finally {
    clearTimeout(timeout)
  }
}
  const input = el("example");
  input.oninput = () => { current?.abort(); result.textContent = ""; };
  el("clear").onclick = () => { input.value = ""; input.oninput(); };
  el("run").onclick = () => {
    const s = input.value;
    if (!/^[ -~]{1,128}$/.test(s)) {
      result.textContent = "Use printable ASCII characters in your example.";
      return;
    }
    const count = re => (s.match(re) || []).length;
    const x = [s.length, count(/[a-z]/g), count(/[A-Z]/g), count(/[0-9]/g),
      count(/[^A-Za-z0-9]/g), new Set(s).size];
    predict({features:x}, r => 'Dataset label · '+['Weak','Medium','Strong'][r.label])
  }
