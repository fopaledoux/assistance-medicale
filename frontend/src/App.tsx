import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  FileText,
  History,
  LoaderCircle,
  LogIn,
  LogOut,
  MessageSquare,
  RefreshCw,
  Send,
  ShieldCheck,
  Upload,
  UserPlus,
} from "lucide-react";
import { ElementType, FormEvent, ReactNode, useEffect, useState } from "react";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
const TOKEN_STORAGE_KEY = "medical-rag-token";

type View = "chat" | "history" | "documents";
type AuthMode = "login" | "register";
type AuthAudience = "user" | "admin";

type User = {
  id: number;
  email: string;
  full_name?: string | null;
  is_superuser: boolean;
};

type RagSource = {
  document_id: string;
  chunk_id: string;
  title: string;
  source: string;
  source_url?: string | null;
  page?: number | null;
  section?: string | null;
  document_type: string;
  citation_label: string;
};

type RagResponse = {
  answer: string;
  sources: RagSource[];
  warning: string;
  cautions: string[];
  safety_flags: string[];
  refused: boolean;
  session_id: number;
  question_message_id: number;
  answer_message_id: number;
};

type FeedbackResponse = {
  id: number;
  answer_message_id: number;
  useful?: boolean | null;
  rating?: number | null;
};

type ChatEntry = {
  question: string;
  response: RagResponse;
};

type ChatMessage = {
  id: number;
  role: string;
  content: string;
  created_at: string;
};

type ChatSession = {
  id: number;
  title?: string | null;
  created_at: string;
  messages: ChatMessage[];
};

type DocumentItem = {
  id: number;
  filename: string;
  storage_path: string;
  storage_backend: string;
  file_hash: string;
  file_size: number;
  content_type?: string | null;
  status: string;
  created_at: string;
};

type DocumentBatchUploadResponse = {
  documents: Array<{ document: DocumentItem; created: boolean }>;
  total: number;
  created_count: number;
  reused_count: number;
};

type ApiError = {
  detail?: string;
};

function audienceFromPath(): AuthAudience {
  return window.location.pathname.startsWith("/admin") ? "admin" : "user";
}

function App() {
  const [token, setToken] = useState<string | null>(() =>
    localStorage.getItem(TOKEN_STORAGE_KEY),
  );
  const [user, setUser] = useState<User | null>(null);
  const [authMode, setAuthMode] = useState<AuthMode>("login");
  const [authAudience, setAuthAudience] = useState<AuthAudience>(() =>
    audienceFromPath(),
  );
  const [activeView, setActiveView] = useState<View>(() =>
    audienceFromPath() === "admin" ? "documents" : "chat",
  );
  const [bootLoading, setBootLoading] = useState(Boolean(token));

  useEffect(() => {
    function syncAudienceFromPath() {
      const nextAudience = audienceFromPath();
      setAuthAudience(nextAudience);
      setActiveView(nextAudience === "admin" ? "documents" : "chat");
    }

    window.addEventListener("popstate", syncAudienceFromPath);
    return () => window.removeEventListener("popstate", syncAudienceFromPath);
  }, []);

  useEffect(() => {
    if (!token) {
      setBootLoading(false);
      return;
    }

    apiRequest<User>("/auth/me", { token })
      .then(setUser)
      .catch(() => {
        localStorage.removeItem(TOKEN_STORAGE_KEY);
        setToken(null);
        setUser(null);
      })
      .finally(() => setBootLoading(false));
  }, [token]);

  function handleAuthenticated(
    nextToken: string,
    nextUser?: User,
    audience: AuthAudience = "user",
  ) {
    localStorage.setItem(TOKEN_STORAGE_KEY, nextToken);
    setToken(nextToken);
    if (nextUser) {
      setUser(nextUser);
    }
    setActiveView(audience === "admin" ? "documents" : "chat");
  }

  function handleLogout() {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
    setToken(null);
    setUser(null);
    setActiveView(authAudience === "admin" ? "documents" : "chat");
  }

  if (bootLoading) {
    return <FullscreenLoader label="Chargement de la session" />;
  }

  if (!token || !user) {
    return (
      <AuthScreen
        audience={authAudience}
        mode={authMode}
        setMode={setAuthMode}
        onAuthenticated={handleAuthenticated}
      />
    );
  }

  if (authAudience === "admin" && !user.is_superuser) {
    return <AdminAccessDenied user={user} onLogout={handleLogout} />;
  }

  return (
    <AppShell
      audience={authAudience}
      activeView={activeView}
      setActiveView={setActiveView}
      user={user}
      onLogout={handleLogout}
    >
      {activeView === "chat" && <ChatPage token={token} />}
      {activeView === "history" && <HistoryPage token={token} />}
      {activeView === "documents" && (
        <DocumentsPage
          canManageDocuments={authAudience === "admin" && user.is_superuser}
          token={token}
        />
      )}
    </AppShell>
  );
}

function AuthScreen({
  audience,
  mode,
  setMode,
  onAuthenticated,
}: {
  audience: AuthAudience;
  mode: AuthMode;
  setMode: (mode: AuthMode) => void;
  onAuthenticated: (
    token: string,
    user?: User,
    audience?: AuthAudience,
  ) => void;
}) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const isRegister = mode === "register";
  const isAdminAudience = audience === "admin";

  async function submit(event: FormEvent) {
    event.preventDefault();
    setLoading(true);
    setError(null);

    try {
      if (isRegister) {
        await apiRequest<User>(isAdminAudience ? "/auth/register-admin" : "/auth/register", {
          method: "POST",
          body: { email, password, full_name: fullName || null },
        });
      }

      const tokenResponse = await apiRequest<{ access_token: string }>(
        "/auth/login",
        {
          method: "POST",
          body: { email, password },
        },
      );
      const nextUser = await apiRequest<User>("/auth/me", {
        token: tokenResponse.access_token,
      });
      if (isAdminAudience && !nextUser.is_superuser) {
        throw new Error(
          "Ce compte est un compte utilisateur. Connectez-vous cote utilisateur ou utilisez un compte administrateur.",
        );
      }
      onAuthenticated(tokenResponse.access_token, nextUser, audience);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen bg-zinc-50 text-zinc-950">
      <div className="mx-auto grid min-h-screen w-full max-w-6xl items-center gap-8 px-5 py-8 lg:grid-cols-[0.95fr_1.05fr]">
        <section>
          <div className="inline-flex items-center gap-2 border border-teal-200 bg-teal-50 px-3 py-1 text-sm font-medium text-teal-800">
            <ShieldCheck size={16} aria-hidden="true" />
            Assistant medical RAG
          </div>
          <h1 className="mt-5 max-w-2xl text-4xl font-semibold leading-tight md:text-5xl">
            Consultation documentaire prudente, sourcee et en francais.
          </h1>
          <p className="mt-5 max-w-xl text-base leading-7 text-zinc-600">
            {isAdminAudience
              ? "Connectez-vous via l'espace admin pour gerer les documents et leurs metadonnees."
              : "Connectez-vous pour interroger vos documents et consulter les sources utilisees."}
          </p>
        </section>

        <section className="border border-zinc-200 bg-white p-6 shadow-sm">
          <div className="flex items-center justify-between gap-3 border border-zinc-200 bg-zinc-50 px-3 py-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-teal-900">
              {isAdminAudience ? (
                <ShieldCheck size={16} aria-hidden="true" />
              ) : (
                <MessageSquare size={16} aria-hidden="true" />
              )}
              {isAdminAudience ? "Espace admin" : "Espace utilisateur"}
            </div>
            <a
              className="text-xs font-medium text-zinc-600 hover:text-teal-800"
              href={isAdminAudience ? "/" : "/admin"}
            >
              {isAdminAudience ? "Aller cote utilisateur" : "Acces admin"}
            </a>
          </div>

          <div className="mt-6 flex items-center justify-between gap-3">
            <div>
              <h2 className="text-xl font-semibold">
                {isRegister
                  ? isAdminAudience
                    ? "Creer un compte admin"
                    : "Creer un compte utilisateur"
                  : isAdminAudience
                    ? "Connexion administrateur"
                    : "Connexion utilisateur"}
              </h2>
              <p className="mt-1 text-sm text-zinc-600">
                {isAdminAudience
                  ? "Acces reserve a la gestion documentaire et aux metadonnees."
                  : "Acces au chatbot medical, a l'historique et aux sources."}
              </p>
            </div>
            {isRegister ? (
              <UserPlus className="text-teal-700" aria-hidden="true" />
            ) : (
              <LogIn className="text-teal-700" aria-hidden="true" />
            )}
          </div>

          <form className="mt-6 grid gap-4" onSubmit={submit}>
            {isRegister && (
              <Field label="Nom complet">
                <input
                  className="input"
                  value={fullName}
                  onChange={(event) => setFullName(event.target.value)}
                  placeholder="Marie Dupont"
                />
              </Field>
            )}
            <Field label="Email">
              <input
                className="input"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                placeholder="marie@example.com"
                type="email"
                required
              />
            </Field>
            <Field label="Mot de passe">
              <input
                className="input"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                placeholder="8 caracteres minimum"
                type="password"
                required
              />
            </Field>

            {error && <ErrorNotice message={error} />}

            <button className="primary-button" disabled={loading} type="submit">
              {loading && <LoaderCircle className="animate-spin" size={18} />}
              {isRegister
                ? isAdminAudience
                  ? "Creer le compte admin"
                  : "Creer le compte utilisateur"
                : isAdminAudience
                  ? "Entrer cote admin"
                  : "Entrer cote utilisateur"}
            </button>
          </form>

          <button
            className="mt-5 text-sm font-medium text-teal-700 hover:text-teal-900"
            onClick={() => {
              setError(null);
              setMode(isRegister ? "login" : "register");
            }}
            type="button"
          >
            {isRegister
              ? "J'ai deja un compte"
              : isAdminAudience
                ? "Creer un compte admin"
                : "Creer un compte utilisateur"}
          </button>
        </section>
      </div>
    </main>
  );
}

function AppShell({
  audience,
  activeView,
  setActiveView,
  user,
  onLogout,
  children,
}: {
  audience: AuthAudience;
  activeView: View;
  setActiveView: (view: View) => void;
  user: User;
  onLogout: () => void;
  children: ReactNode;
}) {
  const nav = [
    { id: "chat" as const, label: "Chat medical", icon: MessageSquare },
    { id: "history" as const, label: "Historique", icon: History },
    ...(audience === "admin"
      ? [
          {
            id: "documents" as const,
            label: "Documents admin",
            icon: FileText,
          },
        ]
      : []),
  ];

  return (
    <main className="min-h-screen bg-zinc-50 text-zinc-950">
      <div className="grid min-h-screen lg:grid-cols-[260px_1fr]">
        <aside className="border-r border-zinc-200 bg-white px-4 py-5">
          <div className="flex items-center gap-3 border-b border-zinc-200 pb-5">
            <div className="flex h-10 w-10 items-center justify-center bg-teal-700 text-white">
              <Bot size={20} aria-hidden="true" />
            </div>
            <div>
              <p className="font-semibold">Medical RAG</p>
              <p className="text-xs text-zinc-500">
                {audience === "admin" ? "Espace administrateur" : "Espace utilisateur"}
              </p>
            </div>
          </div>

          <nav className="mt-5 grid gap-1">
            {nav.map((item) => {
              const Icon = item.icon;
              const active = activeView === item.id;
              return (
                <button
                  className={`flex h-11 items-center gap-3 border px-3 text-left text-sm font-medium ${
                    active
                      ? "border-teal-200 bg-teal-50 text-teal-900"
                      : "border-transparent text-zinc-600 hover:border-zinc-200 hover:bg-zinc-50"
                  }`}
                  key={item.id}
                  onClick={() => setActiveView(item.id)}
                  type="button"
                >
                  <Icon size={18} aria-hidden="true" />
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="mt-8 border-t border-zinc-200 pt-4">
            <p className="truncate text-sm font-medium">{user.full_name || user.email}</p>
            <p className="truncate text-xs text-zinc-500">{user.email}</p>
            <p
              className={`mt-2 inline-flex border px-2 py-1 text-xs font-medium ${
                user.is_superuser
                  ? "border-teal-200 bg-teal-50 text-teal-800"
                  : "border-zinc-200 bg-zinc-50 text-zinc-600"
              }`}
            >
              {user.is_superuser ? "Administrateur" : "Utilisateur"}
            </p>
            <button
              className="mt-4 flex h-10 w-full items-center justify-center gap-2 border border-zinc-200 bg-white text-sm font-medium text-zinc-700 hover:bg-zinc-50"
              onClick={onLogout}
              type="button"
            >
              <LogOut size={16} aria-hidden="true" />
              Deconnexion
            </button>
          </div>
        </aside>

        <section className="min-w-0 px-5 py-5 lg:px-8">{children}</section>
      </div>
    </main>
  );
}

function AdminAccessDenied({
  user,
  onLogout,
}: {
  user: User;
  onLogout: () => void;
}) {
  return (
    <main className="flex min-h-screen items-center justify-center bg-zinc-50 px-5 text-zinc-950">
      <section className="w-full max-w-md border border-zinc-200 bg-white p-6 shadow-sm">
        <div className="flex h-11 w-11 items-center justify-center bg-amber-50 text-amber-700">
          <ShieldCheck size={22} aria-hidden="true" />
        </div>
        <h1 className="mt-5 text-xl font-semibold">Acces admin reserve</h1>
        <p className="mt-2 text-sm leading-6 text-zinc-600">
          Le compte {user.email} est connecte comme utilisateur. Utilisez un compte
          administrateur pour acceder a /admin.
        </p>
        <div className="mt-5 grid gap-3 sm:grid-cols-2">
          <a className="secondary-button justify-center" href="/">
            Cote utilisateur
          </a>
          <button className="primary-button" onClick={onLogout} type="button">
            <LogOut size={16} aria-hidden="true" />
            Changer de compte
          </button>
        </div>
      </section>
    </main>
  );
}

function ChatPage({ token }: { token: string }) {
  const [question, setQuestion] = useState("");
  const [entries, setEntries] = useState<ChatEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!question.trim()) return;

    const currentQuestion = question.trim();
    setQuestion("");
    setLoading(true);
    setError(null);

    try {
      const response = await apiRequest<RagResponse>("/rag/ask", {
        method: "POST",
        token,
        body: {
          question: currentQuestion,
          top_k: 5,
          min_similarity: 0.2,
        },
      });
      setEntries((current) => [
        { question: currentQuestion, response },
        ...current,
      ]);
    } catch (err) {
      setError(errorMessage(err));
      setQuestion(currentQuestion);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto flex min-h-[calc(100vh-40px)] max-w-6xl flex-col">
      <PageHeader
        eyebrow="Assistant medical"
        title="Chat RAG"
        description="Les reponses sont limitees aux sources indexees et incluent un avertissement medical."
      />

      <form className="mt-5 border border-zinc-200 bg-white p-4" onSubmit={submit}>
        <label className="text-sm font-medium text-zinc-700" htmlFor="question">
          Question
        </label>
        <textarea
          className="mt-2 min-h-28 w-full resize-y border border-zinc-300 px-3 py-2 text-sm outline-none focus:border-teal-600 focus:ring-2 focus:ring-teal-100"
          id="question"
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Posez une question medicale en francais..."
          value={question}
        />
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs text-zinc-500">
            Le systeme refuse de repondre si aucune source pertinente n'est trouvee.
          </p>
          <button className="primary-button w-auto px-4" disabled={loading} type="submit">
            {loading ? <LoaderCircle className="animate-spin" size={18} /> : <Send size={18} />}
            Envoyer
          </button>
        </div>
      </form>

      {error && <div className="mt-4"><ErrorNotice message={error} /></div>}

      <div className="mt-5 grid gap-4">
        {loading && <LoadingPanel label="Generation de la reponse" />}
        {entries.length === 0 && !loading && (
          <EmptyState
            icon={MessageSquare}
            title="Aucune conversation"
            description="Posez une question pour afficher une reponse structuree, les sources utilisees et l'avertissement medical."
          />
        )}
        {entries.map((entry) => (
          <ChatResult
            key={entry.response.answer_message_id}
            entry={entry}
            token={token}
          />
        ))}
      </div>
    </div>
  );
}

function ChatResult({ entry, token }: { entry: ChatEntry; token: string }) {
  const response = entry.response;

  return (
    <article className="border border-zinc-200 bg-white">
      <div className="border-b border-zinc-200 bg-zinc-50 px-4 py-3">
        <p className="text-xs font-medium uppercase text-zinc-500">Question</p>
        <p className="mt-1 text-sm font-medium text-zinc-900">{entry.question}</p>
      </div>
      <div className="grid gap-4 p-4">
        {(response.refused || response.safety_flags.length > 0) && (
          <div className="flex flex-wrap items-center gap-2">
            {response.refused && (
              <span className="border border-amber-200 bg-amber-50 px-2 py-1 text-xs font-medium text-amber-800">
                Reponse refusee
              </span>
            )}
            {response.safety_flags.map((flag) => (
              <span
                className="border border-rose-200 bg-rose-50 px-2 py-1 text-xs font-medium text-rose-800"
                key={flag}
              >
                {flag}
              </span>
            ))}
          </div>
        )}

        <section className="border border-zinc-200 bg-white p-3">
          <h3 className="text-sm font-semibold text-zinc-900">Reponse generee</h3>
          <p className="mt-2 whitespace-pre-wrap text-sm leading-7 text-zinc-800">
            {response.answer}
          </p>
        </section>

        <WarningPanel warning={response.warning} cautions={response.cautions} />
        <SourcesPanel sources={response.sources} />
        <FeedbackControls
          answerMessageId={response.answer_message_id}
          token={token}
        />
      </div>
    </article>
  );
}

function FeedbackControls({
  answerMessageId,
  token,
}: {
  answerMessageId: number;
  token: string;
}) {
  const [useful, setUseful] = useState<boolean | null>(null);
  const [rating, setRating] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function submitFeedback(nextUseful: boolean | null, nextRating: number | null) {
    setUseful(nextUseful);
    setRating(nextRating);
    setLoading(true);
    setMessage(null);
    setError(null);

    try {
      await apiRequest<FeedbackResponse>("/rag/feedback", {
        method: "POST",
        token,
        body: {
          answer_message_id: answerMessageId,
          useful: nextUseful,
          rating: nextRating,
        },
      });
      setMessage("Feedback enregistre.");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="border border-zinc-200 bg-zinc-50 p-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm font-semibold text-zinc-900">Votre feedback</p>
        {loading && (
          <span className="inline-flex items-center gap-2 text-xs text-zinc-500">
            <LoaderCircle className="animate-spin" size={14} />
            Enregistrement
          </span>
        )}
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        <button
          className={`secondary-button w-auto px-3 ${
            useful === true ? "border-emerald-300 bg-emerald-50 text-emerald-800" : ""
          }`}
          disabled={loading}
          onClick={() => submitFeedback(true, rating)}
          type="button"
        >
          Utile
        </button>
        <button
          className={`secondary-button w-auto px-3 ${
            useful === false ? "border-rose-300 bg-rose-50 text-rose-800" : ""
          }`}
          disabled={loading}
          onClick={() => submitFeedback(false, rating)}
          type="button"
        >
          Pas utile
        </button>
        {[1, 2, 3, 4, 5].map((value) => (
          <button
            className={`h-10 w-10 border text-sm font-semibold ${
              rating === value
                ? "border-teal-300 bg-teal-50 text-teal-900"
                : "border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50"
            }`}
            disabled={loading}
            key={value}
            onClick={() => submitFeedback(useful, value)}
            type="button"
          >
            {value}
          </button>
        ))}
      </div>
      {message && <p className="mt-2 text-xs font-medium text-emerald-700">{message}</p>}
      {error && <p className="mt-2 text-xs font-medium text-rose-700">{error}</p>}
    </section>
  );
}

function SourcesPanel({ sources }: { sources: RagSource[] }) {
  if (sources.length === 0) {
    return (
      <div className="border border-zinc-200 bg-zinc-50 p-3 text-sm text-zinc-600">
        Aucune source pertinente retenue.
      </div>
    );
  }

  return (
    <section>
      <h3 className="text-sm font-semibold text-zinc-900">Sources utilisees</h3>
      <div className="mt-3 grid gap-3">
        {sources.map((source) => (
          <article className="border border-zinc-200 p-3" key={source.chunk_id}>
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="font-medium text-zinc-900">{source.title || source.source}</p>
                <p className="mt-1 text-xs text-zinc-500">
                  {source.source}
                  {source.page ? ` · page ${source.page}` : ""}
                  {source.section ? ` · ${source.section}` : ""}
                </p>
              </div>
            </div>
            <p className="mt-2 text-xs text-zinc-500">{source.citation_label}</p>
          </article>
        ))}
      </div>
    </section>
  );
}

function HistoryPage({ token }: { token: string }) {
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function loadHistory() {
    setLoading(true);
    setError(null);
    try {
      setSessions(await apiRequest<ChatSession[]>("/chat/sessions", { token }));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadHistory();
  }, [token]);

  return (
    <div className="mx-auto max-w-6xl">
      <PageHeader
        eyebrow="Historique"
        title="Questions et reponses"
        description="Consultez les sessions stockees dans PostgreSQL."
        action={
          <button className="secondary-button" onClick={loadHistory} type="button">
            <RefreshCw size={16} />
            Actualiser
          </button>
        }
      />

      <div className="mt-5 grid gap-4">
        {loading && <LoadingPanel label="Chargement de l'historique" />}
        {error && <ErrorNotice message={error} />}
        {!loading && !error && sessions.length === 0 && (
          <EmptyState
            icon={History}
            title="Aucune session"
            description="Les conversations RAG apparaitront ici."
          />
        )}
        {sessions.map((session) => (
          <article className="border border-zinc-200 bg-white p-4" key={session.id}>
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 pb-3">
              <div>
                <h3 className="font-semibold text-zinc-900">
                  {session.title || `Session ${session.id}`}
                </h3>
                <p className="text-xs text-zinc-500">
                  {new Date(session.created_at).toLocaleString("fr-FR")}
                </p>
              </div>
              <span className="text-xs font-medium text-zinc-500">
                {session.messages.length} messages
              </span>
            </div>
            <div className="mt-3 grid gap-3">
              {session.messages.map((message) => (
                <HistoryMessage key={message.id} message={message} />
              ))}
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}

function HistoryMessage({ message }: { message: ChatMessage }) {
  const parsed = parseStoredAnswer(message.content);

  return (
    <div className="border border-zinc-200 bg-zinc-50 p-3">
      <div className="flex items-center justify-between gap-3">
        <span className="text-xs font-semibold uppercase text-zinc-500">
          {message.role}
        </span>
        <span className="text-xs text-zinc-500">
          {new Date(message.created_at).toLocaleString("fr-FR")}
        </span>
      </div>
      <p className="mt-2 whitespace-pre-wrap text-sm leading-6 text-zinc-800">
        {parsed?.answer || message.content}
      </p>
    </div>
  );
}

function DocumentsPage({
  canManageDocuments,
  token,
}: {
  canManageDocuments: boolean;
  token: string;
}) {
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [files, setFiles] = useState<File[]>([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  async function loadDocuments() {
    setLoading(true);
    setError(null);
    try {
      setDocuments(await apiRequest<DocumentItem[]>("/documents", { token }));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }

  async function uploadDocument(event: FormEvent) {
    event.preventDefault();
    if (!canManageDocuments) return;
    if (files.length === 0) return;
    setUploading(true);
    setError(null);
    setNotice(null);

    try {
      const body = new FormData();
      files.forEach((selectedFile) => body.append("files", selectedFile));
      const response = await apiRequest<DocumentBatchUploadResponse>(
        "/documents/upload/batch",
        {
          method: "POST",
          token,
          formData: body,
        },
      );
      setNotice(
        `${response.created_count} document(s) ajoute(s), ${response.reused_count} deja present(s).`,
      );
      setFiles([]);
      await loadDocuments();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setUploading(false);
    }
  }

  useEffect(() => {
    loadDocuments();
  }, [token]);

  return (
    <div className="mx-auto max-w-6xl">
      <PageHeader
        eyebrow="Documents"
        title="Depot et metadonnees"
        description="Les fichiers lourds restent sur disque; PostgreSQL conserve les metadonnees."
        action={
          <button className="secondary-button" onClick={loadDocuments} type="button">
            <RefreshCw size={16} />
            Actualiser
          </button>
        }
      />

      {canManageDocuments ? (
        <form className="mt-5 border border-zinc-200 bg-white p-4" onSubmit={uploadDocument}>
          <label className="text-sm font-medium text-zinc-700" htmlFor="document">
            Ajouter un document
          </label>
          <div className="mt-2 flex flex-col gap-3 sm:flex-row">
            <input
              className="input"
              id="document"
              multiple
              onChange={(event) =>
                setFiles(Array.from(event.target.files ?? []))
              }
              type="file"
            />
            <button className="primary-button w-full sm:w-auto" disabled={files.length === 0 || uploading} type="submit">
              {uploading ? <LoaderCircle className="animate-spin" size={18} /> : <Upload size={18} />}
              Televerser {files.length > 1 ? `${files.length} fichiers` : ""}
            </button>
          </div>
          {files.length > 0 && (
            <p className="mt-2 text-xs text-zinc-500">
              {files.length} fichier(s) selectionne(s).
            </p>
          )}
        </form>
      ) : (
        <div className="mt-5 flex items-start gap-2 border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <ShieldCheck className="mt-0.5 shrink-0" size={18} aria-hidden="true" />
          <p>
            Seul un administrateur peut televerser des documents. Vous pouvez
            consulter ici les documents associes a votre compte.
          </p>
        </div>
      )}

      <div className="mt-4 grid gap-3">
        {notice && <SuccessNotice message={notice} />}
        {error && <ErrorNotice message={error} />}
        {loading && <LoadingPanel label="Chargement des documents" />}
        {!loading && documents.length === 0 && !error && (
          <EmptyState
            icon={FileText}
            title="Aucun document"
            description="Les fichiers televerses apparaitront ici avec leur hash et leur chemin."
          />
        )}
        {documents.map((document) => (
          <article className="border border-zinc-200 bg-white p-4" key={document.id}>
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h3 className="font-semibold text-zinc-900">{document.filename}</h3>
                <p className="mt-1 text-xs text-zinc-500">{document.storage_path}</p>
              </div>
              <span className="border border-emerald-200 bg-emerald-50 px-2 py-1 text-xs font-medium text-emerald-800">
                {document.status}
              </span>
            </div>
            <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-3">
              <Meta label="Taille" value={formatBytes(document.file_size)} />
              <Meta label="Backend" value={document.storage_backend} />
              <Meta label="Type" value={document.content_type || "inconnu"} />
            </dl>
            <p className="mt-3 break-all text-xs text-zinc-500">{document.file_hash}</p>
          </article>
        ))}
      </div>
    </div>
  );
}

function PageHeader({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-4 border-b border-zinc-200 pb-4">
      <div>
        <p className="text-xs font-semibold uppercase text-teal-700">{eyebrow}</p>
        <h1 className="mt-1 text-2xl font-semibold text-zinc-950">{title}</h1>
        <p className="mt-1 max-w-2xl text-sm text-zinc-600">{description}</p>
      </div>
      {action}
    </header>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="grid gap-2 text-sm font-medium text-zinc-700">
      {label}
      {children}
    </label>
  );
}

function WarningPanel({
  warning,
  cautions,
}: {
  warning: string;
  cautions: string[];
}) {
  return (
    <section className="border border-amber-200 bg-amber-50 p-3 text-sm text-amber-950">
      <div className="flex items-start gap-2">
        <AlertTriangle className="mt-0.5 shrink-0" size={18} aria-hidden="true" />
        <div>
          <p className="font-semibold">Avertissement medical</p>
          <p className="mt-1 leading-6">{warning}</p>
          {cautions.length > 0 && (
            <ul className="mt-2 list-disc space-y-1 pl-5">
              {cautions.map((caution) => (
                <li key={caution}>{caution}</li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </section>
  );
}

function EmptyState({
  icon: Icon,
  title,
  description,
}: {
  icon: ElementType;
  title: string;
  description: string;
}) {
  return (
    <div className="border border-dashed border-zinc-300 bg-white p-8 text-center">
      <Icon className="mx-auto text-zinc-400" size={28} aria-hidden="true" />
      <h2 className="mt-3 font-semibold text-zinc-900">{title}</h2>
      <p className="mt-1 text-sm text-zinc-600">{description}</p>
    </div>
  );
}

function LoadingPanel({ label }: { label: string }) {
  return (
    <div className="flex items-center gap-3 border border-zinc-200 bg-white p-4 text-sm text-zinc-600">
      <LoaderCircle className="animate-spin text-teal-700" size={18} />
      {label}
    </div>
  );
}

function FullscreenLoader({ label }: { label: string }) {
  return (
    <main className="flex min-h-screen items-center justify-center bg-zinc-50 text-zinc-700">
      <LoadingPanel label={label} />
    </main>
  );
}

function ErrorNotice({ message }: { message: string }) {
  return (
    <div className="flex items-start gap-2 border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
      <AlertTriangle className="mt-0.5 shrink-0" size={18} />
      <span>{message}</span>
    </div>
  );
}

function SuccessNotice({ message }: { message: string }) {
  return (
    <div className="flex items-start gap-2 border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">
      <CheckCircle2 className="mt-0.5 shrink-0" size={18} />
      <span>{message}</span>
    </div>
  );
}

function Meta({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-xs font-medium uppercase text-zinc-500">{label}</dt>
      <dd className="mt-1 text-zinc-800">{value}</dd>
    </div>
  );
}

async function apiRequest<T>(
  path: string,
  options: {
    method?: string;
    token?: string;
    body?: unknown;
    formData?: FormData;
  } = {},
): Promise<T> {
  const headers = new Headers();
  if (options.token) {
    headers.set("Authorization", `Bearer ${options.token}`);
  }
  if (options.body) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: options.method ?? "GET",
    headers,
    body: options.formData ?? (options.body ? JSON.stringify(options.body) : undefined),
  });

  if (!response.ok) {
    let payload: ApiError | null = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    throw new Error(payload?.detail || `Erreur HTTP ${response.status}`);
  }

  return response.json() as Promise<T>;
}

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Une erreur est survenue.";
}

function parseStoredAnswer(content: string): { answer?: string } | null {
  try {
    const parsed = JSON.parse(content);
    if (typeof parsed === "object" && parsed !== null) {
      return parsed;
    }
  } catch {
    return null;
  }
  return null;
}

function formatBytes(value: number) {
  if (value < 1024) return `${value} o`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} Ko`;
  return `${(value / (1024 * 1024)).toFixed(1)} Mo`;
}

export default App;
