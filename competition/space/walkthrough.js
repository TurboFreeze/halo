const promptBlock = document.querySelector("#a-lookup-task-step-by-step ~ pre code");
const promptLines = promptBlock.textContent.trimEnd().split("\n");
const query = promptLines.find(line => line.startsWith("Start at "));
const [, start, requested] = query.match(/^Start at (\w+) and follow exactly (\d+) links\.$/);
const links = new Map(promptLines.filter(line => /^\w+ -> \w+$/.test(line))
  .map(line => line.split(" -> ")));
const path = [start];
for (let hop = 0; hop < Number(requested); hop++) {
  path.push(links.get(path.at(-1)));
}
const endpoint = path.at(-1);
const answer = promptLines.find(line => new RegExp(`^[A-Z]\\. ${endpoint}$`).test(line));

const controls = document.createElement("div");
controls.className = "walkthrough";
controls.innerHTML = `
  <h3>Follow the seven-hop lookup</h3>
  <div class="walkthrough-actions">
    <button type="button" data-move="start">Reset</button>
    <button type="button" data-move="back">Previous hop</button>
    <button type="button" data-move="next">Next hop</button>
  </div>
  <div aria-live="polite"><p></p><code></code></div>
`;
const prompt = promptBlock.closest("pre");
prompt.before(controls);
prompt.classList.add("walkthrough-prompt");
const status = controls.querySelector("p");
const trail = controls.querySelector("code");
const back = controls.querySelector('[data-move="back"]');
const next = controls.querySelector('[data-move="next"]');
const lines = promptLines.map(line => {
  const span = document.createElement("span");
  span.textContent = line;
  return span;
});
promptBlock.replaceChildren(...lines.flatMap(line => [line, "\n"]));

let step = 0;
function renderStep() {
  const current = path[step];
  const complete = step === path.length - 1;
  status.textContent = complete
    ? `Hop ${step} of ${requested} · Stop at ${current}. Answer ${answer}.`
    : `Hop ${step} of ${requested} · At ${current}. Follow the highlighted row to ${links.get(current)}.`;
  trail.textContent = path.slice(0, step + 1).join(" → ");
  for (const line of lines) {
    line.classList.toggle("current-row", complete
      ? line.textContent === answer
      : line.textContent.startsWith(`${current} -> `));
  }
  // Keep focus on the controls when a step reaches either end of the path.
  back.setAttribute("aria-disabled", String(step === 0));
  next.setAttribute("aria-disabled", String(complete));
}

back.addEventListener("click", () => {
  step = Math.max(0, step - 1);
  renderStep();
});
next.addEventListener("click", () => {
  step = Math.min(path.length - 1, step + 1);
  renderStep();
});
controls.querySelector('[data-move="start"]').addEventListener("click", () => {
  step = 0;
  renderStep();
});
renderStep();
