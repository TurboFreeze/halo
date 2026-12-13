const explorer = document.querySelector("#results-explorer");
const layout = document.querySelector("#explorer-layout");
const hop = document.querySelector("#explorer-hop");
const depth = document.querySelector("#explorer-depth");
const split = document.querySelector("#explorer-split");
const chart = document.querySelector("#explorer-chart");

const models = { base: "Base", sft: "SFT", grpo: "SFT → GRPO" };
const outcomes = ["Correct hop", "Earlier hop", "Later hop", "Off-chain", "Outside table"];
const percent = value => `${value.toFixed(1)}%`;

function render(results) {
  const selected = results[layout.value][hop.value];
  const total = selected.base.reduce((sum, count) => sum + count, 0);
  depth.value = hop.value;
  const partition = Number(hop.value) <= 6 ? "Validation" : "Held-out transfer";
  split.textContent = `${partition} · ${total} matched cases per checkpoint`;

  chart.innerHTML = Object.entries(models).map(([key, label]) => {
    const counts = selected[key];
    const shares = counts.map(count => 100 * count / total);
    const gain = 100 * (counts[0] - selected.base[0]) / total;
    const delta = key === "base" ? "" : ` · ${gain > 0 ? "+" : ""}${gain.toFixed(1)} pp vs base`;
    return `<p><strong>${label}</strong> · ${percent(shares[0])} correct${delta}</p>
      <div class="outcome-bar" aria-hidden="true">
        ${shares.map((share, index) => `<span class="outcome-${index}" style="width:${share}%"
          title="${outcomes[index]} · ${counts[index]} of ${total}"></span>`).join("")}
      </div>
      <ul class="outcome-breakdown">
        ${outcomes.map((name, index) => `<li><span class="outcome-${index}"></span>
          ${name} ${percent(shares[index])}</li>`).join("")}
      </ul>`;
  }).join("");
}

fetch("results.json").then(response => {
  if (!response.ok) throw new Error("Could not load outcome counts");
  return response.json();
}).then(results => {
  render(results);
  explorer.hidden = false;
  layout.addEventListener("change", () => render(results));
  hop.addEventListener("input", () => render(results));
}).catch(error => console.error(error));
