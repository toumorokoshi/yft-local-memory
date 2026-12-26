import type { ExtensionAPI, ExtensionContext, SessionShutdownEvent } from "@earendil-works/pi-coding-agent";

export const DEFAULT_LOCAL_MEMORY_URL = "http://127.0.0.1:8765";
export const DEFAULT_TURN_TIMEOUT_MS = 10_000;
export const DEFAULT_FLUSH_TIMEOUT_MS = 30_000;

export interface LocalMemoryConfig {
	baseUrl: string;
	userId: string;
	turnTimeoutMs: number;
	flushTimeoutMs: number;
}

export interface ExtractedTurn {
	entryId: string;
	role: "user" | "assistant";
	content: string;
	createTime: string;
}

export interface IndexResult {
	indexedIds: string[];
	postedCount: number;
	flushed: boolean;
	error?: string;
}

export interface Logger {
	warn(message: string): void;
}

export interface ExtensionOptions {
	env?: Record<string, string | undefined>;
	logger?: Logger;
	fetchFn?: typeof fetch;
}

interface ContentBlockLike {
	type?: unknown;
	text?: unknown;
}

interface MessageLike {
	role?: unknown;
	content?: unknown;
	timestamp?: unknown;
}

export interface SessionEntryLike {
	type?: unknown;
	id?: unknown;
	timestamp?: unknown;
	message?: MessageLike;
}

function parsePositiveInt(value: string | undefined, fallback: number): number {
	if (!value) {
		return fallback;
	}
	const parsed = Number.parseInt(value, 10);
	return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

export function resolveConfig(
	env: Record<string, string | undefined> = process.env,
): LocalMemoryConfig {
	const rawUrl = (env.LOCAL_MEMORY_URL ?? DEFAULT_LOCAL_MEMORY_URL).trim();
	const baseUrl = (rawUrl || DEFAULT_LOCAL_MEMORY_URL).replace(/\/+$/, "");

	const rawUserId = (env.LOCAL_MEMORY_USER_ID ?? env.USER ?? "default").trim();
	const userId = rawUserId || "default";

	const turnTimeoutMs = parsePositiveInt(env.LOCAL_MEMORY_TURN_TIMEOUT_MS, DEFAULT_TURN_TIMEOUT_MS);
	const flushTimeoutMs = parsePositiveInt(
		env.LOCAL_MEMORY_FLUSH_TIMEOUT_MS,
		DEFAULT_FLUSH_TIMEOUT_MS,
	);

	return {
		baseUrl,
		userId,
		turnTimeoutMs,
		flushTimeoutMs,
	};
}

export function extractTextContent(content: unknown): string {
	if (typeof content === "string") {
		return content.trim();
	}
	if (!Array.isArray(content)) {
		return "";
	}
	const parts: string[] = [];
	for (const block of content) {
		if (!block || typeof block !== "object") {
			continue;
		}
		const candidate = block as ContentBlockLike;
		if (candidate.type === "text" && typeof candidate.text === "string") {
			const trimmed = candidate.text.trim();
			if (trimmed.length > 0) {
				parts.push(trimmed);
			}
		}
	}
	return parts.join("\n").trim();
}

export function normalizeTimestamp(
	entryTimestamp?: unknown,
	messageTimestamp?: unknown,
	fallbackNow: () => Date = () => new Date(),
): string {
	if (typeof entryTimestamp === "string" && entryTimestamp.trim().length > 0) {
		const date = new Date(entryTimestamp);
		if (!Number.isNaN(date.getTime())) {
			return date.toISOString();
		}
	}
	if (typeof messageTimestamp === "number" && Number.isFinite(messageTimestamp)) {
		const date = new Date(messageTimestamp);
		if (!Number.isNaN(date.getTime())) {
			return date.toISOString();
		}
	}
	if (typeof messageTimestamp === "string" && messageTimestamp.trim().length > 0) {
		const date = new Date(messageTimestamp);
		if (!Number.isNaN(date.getTime())) {
			return date.toISOString();
		}
	}
	return fallbackNow().toISOString();
}

export function extractTurns(
	entries: readonly SessionEntryLike[],
	fallbackNow: () => Date = () => new Date(),
): ExtractedTurn[] {
	const turns: ExtractedTurn[] = [];
	for (let i = 0; i < entries.length; i++) {
		const entry = entries[i];
		if (!entry || entry.type !== "message" || !entry.message) {
			continue;
		}
		const role = entry.message.role;
		if (role !== "user" && role !== "assistant") {
			continue;
		}
		const content = extractTextContent(entry.message.content);
		if (content.length === 0) {
			continue;
		}
		const entryId =
			typeof entry.id === "string" && entry.id.length > 0 ? entry.id : `entry-${i}`;
		const createTime = normalizeTimestamp(
			entry.timestamp,
			entry.message.timestamp,
			fallbackNow,
		);
		turns.push({
			entryId,
			role,
			content,
			createTime,
		});
	}
	return turns;
}

async function postJson(
	fetchFn: typeof fetch,
	url: string,
	body: Record<string, unknown>,
	timeoutMs: number,
): Promise<void> {
	const response = await fetchFn(url, {
		method: "POST",
		headers: {
			"Content-Type": "application/json",
		},
		body: JSON.stringify(body),
		signal: AbortSignal.timeout(timeoutMs),
	});

	if (!response.ok) {
		const detail = await response.text().catch(() => "");
		const suffix = detail ? `: ${detail.slice(0, 200)}` : "";
		throw new Error(`HTTP ${response.status} from ${url}${suffix}`);
	}
}

export async function indexSessionTurns(
	runId: string,
	turns: readonly ExtractedTurn[],
	config: LocalMemoryConfig,
	options: {
		fetchFn?: typeof fetch;
		logger?: Logger;
	} = {},
): Promise<IndexResult> {
	const fetchFn = options.fetchFn ?? fetch;
	const logger = options.logger ?? console;
	const indexedIds: string[] = [];

	if (turns.length === 0) {
		return { indexedIds, postedCount: 0, flushed: false };
	}

	const turnsUrl = `${config.baseUrl}/turns`;
	const flushUrl = `${config.baseUrl}/turns:flush`;

	for (const turn of turns) {
		try {
			await postJson(
				fetchFn,
				turnsUrl,
				{
					user_id: config.userId,
					run_id: runId,
					role: turn.role,
					content: turn.content,
					create_time: turn.createTime,
					auto_flush: false,
				},
				config.turnTimeoutMs,
			);
			indexedIds.push(turn.entryId);
		} catch (err) {
			const message = err instanceof Error ? err.message : String(err);
			logger.warn(
				`[local-memory] Failed to post turn ${turn.entryId} for session ${runId}: ${message}`,
			);
			return {
				indexedIds,
				postedCount: indexedIds.length,
				flushed: false,
				error: message,
			};
		}
	}

	try {
		await postJson(
			fetchFn,
			flushUrl,
			{
				user_id: config.userId,
				run_id: runId,
			},
			config.flushTimeoutMs,
		);
		return {
			indexedIds,
			postedCount: indexedIds.length,
			flushed: true,
		};
	} catch (err) {
		const message = err instanceof Error ? err.message : String(err);
		logger.warn(
			`[local-memory] Failed to flush turns for session ${runId}: ${message}`,
		);
		return {
			indexedIds,
			postedCount: indexedIds.length,
			flushed: false,
			error: message,
		};
	}
}

function getSessionEntries(ctx: ExtensionContext): SessionEntryLike[] {
	const sm = ctx.sessionManager as unknown as {
		getBranch?: () => SessionEntryLike[];
		getEntries?: () => SessionEntryLike[];
	};
	if (typeof sm.getBranch === "function") {
		return sm.getBranch();
	}
	if (typeof sm.getEntries === "function") {
		return sm.getEntries();
	}
	return [];
}

export function createLocalMemoryExtension(options: ExtensionOptions = {}) {
	return function localMemoryExtension(pi: ExtensionAPI): void {
		const indexedBySession = new Map<string, Set<string>>();

		pi.on("session_shutdown", async (event: SessionShutdownEvent, ctx: ExtensionContext) => {
			// Skip extension reloads since the session itself is not closing.
			if (event?.reason === "reload") {
				return;
			}

			try {
				const config = resolveConfig(options.env ?? process.env);
				const sessionId = ctx.sessionManager.getSessionId() || "pi-session";
				const entries = getSessionEntries(ctx);
				const allTurns = extractTurns(entries);

				let indexedSet = indexedBySession.get(sessionId);
				if (!indexedSet) {
					indexedSet = new Set<string>();
					indexedBySession.set(sessionId, indexedSet);
				}

				const pendingTurns = allTurns.filter((turn) => !indexedSet.has(turn.entryId));
				if (pendingTurns.length === 0) {
					return;
				}

				const result = await indexSessionTurns(sessionId, pendingTurns, config, {
					fetchFn: options.fetchFn,
					logger: options.logger,
				});

				for (const id of result.indexedIds) {
					indexedSet.add(id);
				}
			} catch (err) {
				const logger = options.logger ?? console;
				const message = err instanceof Error ? err.message : String(err);
				logger.warn(`[local-memory] Unexpected error during session indexing: ${message}`);
			}
		});
	};
}

export default createLocalMemoryExtension();
