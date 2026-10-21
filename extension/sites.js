// Per-site selectors. Chat UIs change their markup often, so everything
// site-specific lives here and every lookup has a generic fallback
// (any focused textarea / contenteditable, any button labelled "Send").

const FORGELM_SITES = {
  "chatgpt.com": {
    composer: ["#prompt-textarea", "div.ProseMirror[contenteditable='true']", "textarea"],
    send: ["button[data-testid='send-button']", "button[aria-label*='Send' i]"],
  },
  "chat.openai.com": {
    composer: ["#prompt-textarea", "div.ProseMirror[contenteditable='true']", "textarea"],
    send: ["button[data-testid='send-button']", "button[aria-label*='Send' i]"],
  },
  "claude.ai": {
    composer: ["div.ProseMirror[contenteditable='true']", "[contenteditable='true']", "textarea"],
    send: ["button[aria-label='Send message']", "button[aria-label*='Send' i]"],
  },
  "gemini.google.com": {
    composer: ["rich-textarea .ql-editor[contenteditable='true']", ".ql-editor", "[contenteditable='true']"],
    send: ["button.send-button", "button[aria-label*='Send' i]"],
  },
};

function forgelmSite() {
  return FORGELM_SITES[location.hostname] || {
    composer: ["[contenteditable='true']", "textarea"],
    send: ["button[aria-label*='Send' i]"],
  };
}
