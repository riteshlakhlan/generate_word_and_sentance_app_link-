const form = document.getElementById("generator-form");
const modeSelect = document.getElementById("mode");
const wordCountField = document.getElementById("word-count-field");
const promptInput = document.getElementById("prompt");
const charCount = document.getElementById("char-count");
const generateBtn = document.getElementById("generate-btn");
const clearBtn = document.getElementById("clear-btn");
const copyBtn = document.getElementById("copy-btn");
const result = document.getElementById("result");
const resultTitle = document.getElementById("result-title");
const resultMeta = document.getElementById("result-meta");
const errorBox = document.getElementById("error-box");

let latestText = "";

function updateMode() {
  wordCountField.style.display = modeSelect.value === "sentence" ? "flex" : "none";
}
modeSelect.addEventListener("change", updateMode);
updateMode();

promptInput.addEventListener("input", () => {
  charCount.textContent = `${promptInput.value.length} / 1000`;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  const prompt = promptInput.value.trim();
  if (!prompt) {
    showError("Please enter a starting phrase.");
    promptInput.focus();
    return;
  }

  generateBtn.disabled = true;
  generateBtn.querySelector(".btn-text").textContent = "Generating...";
  result.classList.add("empty");
  result.textContent = "Your model is generating text. Please wait...";
  resultTitle.textContent = "Working on your result";
  copyBtn.disabled = true;
  latestText = "";

  const payload = {
    prompt,
    model: document.getElementById("model").value,
    mode: modeSelect.value,
    num_words: Number(document.getElementById("num-words").value)
  };

  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Something went wrong.");

    latestText = data.full_text;
    result.classList.remove("empty");
    result.textContent = modeSelect.value === "next" ? data.result : data.full_text;
    resultTitle.textContent = modeSelect.value === "next" ? "Predicted next word" : "Generated sentence";
    resultMeta.textContent = `${data.model} · ${data.mode}${data.generated_count ? ` · ${data.generated_count} words generated` : ""}`;
    copyBtn.disabled = false;
  } catch (error) {
    result.classList.add("empty");
    result.textContent = "No result was generated.";
    resultTitle.textContent = "Generation unsuccessful";
    showError(error.message);
  } finally {
    generateBtn.disabled = false;
    generateBtn.querySelector(".btn-text").textContent = "Generate text";
  }
});

clearBtn.addEventListener("click", () => {
  promptInput.value = "";
  charCount.textContent = "0 / 1000";
  result.textContent = "Your result will appear here after you generate text.";
  result.classList.add("empty");
  resultTitle.textContent = "Your generated text will appear here";
  resultMeta.textContent = "";
  errorBox.hidden = true;
  latestText = "";
  copyBtn.disabled = true;
});

copyBtn.addEventListener("click", async () => {
  if (!latestText) return;
  try {
    await navigator.clipboard.writeText(latestText);
    copyBtn.textContent = "Copied!";
    setTimeout(() => copyBtn.textContent = "Copy text", 1400);
  } catch {
    showError("Clipboard access was blocked by your browser.");
  }
});

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}
