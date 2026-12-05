import { FormEvent, useEffect, useRef, useState } from "react";
import { api, ChatContext, ChatConversation, ChatMessage, Dataset } from "./api";

type Props = { industry: string; dataset: Dataset | null; compact?: boolean };
function AnswerText({ text }: { text: string }) {
  return <div className="chat-answer">{text.split("\n").map((line, i) => {
    const heading = line.match(/^\*\*(.+)\*\*$/);
    if (heading) return <strong className="chat-answer-heading" key={i}>{heading[1]}</strong>;
    if (line.startsWith("- ")) return <div className="chat-answer-bullet" key={i}>{line.slice(2)}</div>;
    return line ? <p key={i}>{line.replaceAll("**", "")}</p> : <div className="chat-answer-gap" key={i} />;
  })}</div>;
}

export default function ChatAssistant({ industry, dataset, compact = false }: Props) {
  const [conversations, setConversations] = useState<ChatConversation[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [feedback, setFeedback] = useState<Record<number, string>>({});
  const [context, setContext] = useState<ChatContext | null>(null);
  const [contextLoading, setContextLoading] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  async function refreshConversations() {
    try { setConversations((await api.chatConversations()).conversations); } catch { /* keep the current exchange usable */ }
  }
  useEffect(() => { void refreshConversations(); }, []);
  useEffect(() => {
    setConversationId(null); setMessages([]); setError(""); setNotice("");
    let cancelled = false;
    setContextLoading(true); setContext(null);
    api.chatContext(dataset?.id ?? null).then((result) => { if (!cancelled) setContext(result); })
      .catch(() => { if (!cancelled) setError("I couldn’t refresh the dataset context. Please reload the workspace and try again."); })
      .finally(() => { if (!cancelled) setContextLoading(false); });
    return () => { cancelled = true; };
  }, [industry, dataset?.id]);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [messages, busy]);

  async function openConversation(id: string) {
    setBusy(true); setError(""); setNotice("");
    try {
      const result = await api.chatConversation(id);
      if (result.conversation.dataset_id !== (dataset?.id ?? null) || result.conversation.industry !== industry) {
        setConversationId(null); setMessages([]); setNotice("That conversation used a different dataset or industry. It remains in history; start a new conversation for the current workspace.");
      } else { setConversationId(id); setMessages(result.messages); setFeedback(Object.fromEntries(result.messages.flatMap((message, index) => message.rating ? [[index, message.rating]] : []))); }
    } catch (reason) { setError(reason instanceof Error && reason.message !== "Not Found" ? reason.message : "This conversation is unavailable. It may have been deleted; choose another conversation or start a new one."); }
    finally { setBusy(false); }
  }

  async function send(event?: FormEvent, prompt?: string) {
    event?.preventDefault();
    const text = (prompt ?? question).trim();
    if (!text || busy) return;
    setQuestion(""); setError(""); setNotice(""); setBusy(true);
    const userMessage: ChatMessage = { role: "user", content: text, created_at: new Date().toISOString() };
    setMessages((current) => [...current, userMessage]);
    try {
      const result = await api.askChat(text, dataset?.id ?? null, conversationId);
      setConversationId(result.conversation_id);
      setMessages((current) => [...current, { id: result.message_id, role: "assistant", content: result.answer, intent: result.intent, source: result.source, created_at: result.created_at }]);
      await refreshConversations();
    } catch (reason) {
      setMessages((current) => current.slice(0, -1)); setQuestion(text);
      setError(reason instanceof Error && reason.message !== "Not Found" ? reason.message : "The assistant service is unavailable. Restart FastAPI, then retry your question.");
    } finally { setBusy(false); }
  }

  async function clearConversation() {
    if (conversationId) {
      try { await api.deleteChatConversation(conversationId); }
      catch (reason) { setError(reason instanceof Error ? reason.message : "Could not clear this conversation."); return; }
    }
    setConversationId(null); setMessages([]); setError(""); setNotice("Conversation cleared."); await refreshConversations();
  }

  async function rateAnswer(index: number, item: ChatMessage, rating: "helpful" | "not helpful") {
    if (!item.id) return;
    try { await api.chatFeedback(item.id, rating); setFeedback((old) => ({ ...old, [index]: rating })); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Could not save feedback."); }
  }

  const suggestions = context?.suggestions ?? [];
  return <section className={`chat-page ${compact ? "chat-compact" : "page-section"}`}>
    <header className="chat-header"><div><span className="eyebrow">DATANEX ASSISTANT</span><h1>{compact ? "Ask about your data" : "Chat Assistant"}</h1><p>Answers are grounded in your data and verified analysis. Missing information and uncertainty are clearly identified.</p></div><div className="chat-context"><span className="pill">{industry}</span><span className="chat-dataset">{dataset?.name ?? "General guidance · no dataset selected"}</span></div></header>
    {notice && <div className="alert success" role="status">{notice}<button onClick={() => setNotice("")}>Dismiss</button></div>}
    {error && <div className="alert error" role="alert">{error}<button onClick={() => void send(undefined, question)}>Retry</button></div>}
    <div className="chat-layout">
      {!compact && <aside className="surface-card chat-history"><div className="chat-history-heading"><strong>Conversations</strong><button className="text-button" onClick={() => { setConversationId(null); setMessages([]); setNotice(""); }}>New</button></div>{conversations.length ? conversations.map((item) => <button key={item.id} className={`chat-history-item ${conversationId === item.id ? "selected" : ""}`} onClick={() => void openConversation(item.id)}><strong>{item.title}</strong><span>{item.dataset_name ?? "No dataset"} · {new Date(item.updated_at).toLocaleDateString()}</span></button>) : <p className="small-note">Your saved conversations will appear here.</p>}</aside>}
      <div className="surface-card chat-main">
        <div className="chat-messages" aria-live="polite">
          {!messages.length && <div className="chat-welcome"><span className="chat-spark">DN</span><h2>{dataset ? "Your workspace data is ready to explore" : `Your ${industry} workspace is active`}</h2><p>{contextLoading ? "Checking which questions this dataset can answer…" : context?.summary ?? "Ask a general industry question or select a dataset for data-specific findings."}</p>{context && <div className="chat-suitability"><strong>{context.suitability}</strong>{context.supported.length > 0 && <span>Can analyze: {context.supported.join(" · ")}</span>}{context.missing.slice(0, 2).map((item) => <span key={item}>{item}</span>)}</div>}<div className="chat-suggestions">{suggestions.map((item) => <button key={item} onClick={() => void send(undefined, item)} disabled={busy || contextLoading}>{item}</button>)}</div></div>}
          {messages.map((item, index) => <article className={`chat-message ${item.role}`} key={`${item.created_at}-${item.id ?? index}`}><div className="chat-message-label">{item.role === "user" ? "You" : "DataNex · evidence-based"}<time>{new Date(item.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</time></div>{item.role === "assistant" ? <><AnswerText text={item.content} /><div className="chat-message-tools"><span>{item.source === "dataset_analysis" ? "Based on active dataset" : item.source === "industry_knowledge" ? "Industry guidance" : "Industry and dataset"}{item.intent ? ` · ${item.intent.replaceAll("_", " ")}` : ""}</span><button onClick={() => { void navigator.clipboard?.writeText(item.content); setNotice("Answer copied."); }}>Copy</button><button aria-label="Helpful answer" aria-pressed={feedback[index] === "helpful"} onClick={() => void rateAnswer(index, item, "helpful")}>Helpful</button><button aria-label="Unhelpful answer" aria-pressed={feedback[index] === "not helpful"} onClick={() => void rateAnswer(index, item, "not helpful")}>Not helpful</button></div></> : <p className="chat-user-text">{item.content}</p>}</article>)}
          {busy && <div className="chat-thinking"><span className="loader" />Checking the workspace evidence…</div>}
          <div ref={endRef} />
        </div>
        <form className="chat-composer" onSubmit={(event) => void send(event)}><textarea aria-label="Ask DataNex a question" placeholder="Ask a question about your data…" rows={2} maxLength={2000} value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void send(); } }} /><div><button type="button" className="text-button" disabled={!messages.length || busy} onClick={() => void clearConversation()}>Clear conversation</button><span className="small-note">Enter to send · Shift+Enter for a new line</span><button className="button primary" disabled={!question.trim() || busy}> {busy ? "Working…" : "Send"}</button></div></form>
      </div>
    </div>
    <p className="chat-disclosure">Deterministic assistant · Answers are limited to supported DataNex analyses. No external AI provider is configured.</p>
  </section>;
}
