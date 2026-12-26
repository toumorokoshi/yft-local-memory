import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { describe, it } from "node:test";
import {
	createLocalMemoryExtension,
	extractTextContent,
	extractTurns,
	normalizeTimestamp,
	resolveConfig,
	type SessionEntryLike,
} from "./index.ts";

interface RecordedRequest {
	method: string;
	url: string;
	body: Record<string, unknown>;
}

async function startMockServer(
	handler?: (req: RecordedRequest, res: http.ServerResponse) => void,
): Promise<{
	url: string;
	requests: RecordedRequest[];
	close: () => Promise<void>;
}> {
	const requests: RecordedRequest[] = [];
	const server = http.createServer((req, res) => {
		const chunks: Buffer[] = [];
		req.on("data", (chunk: Buffer) => chunks.push(chunk));
		req.on("end", () => {
			const raw = Buffer.concat(chunks).toString("utf8");
			const body = raw ? (JSON.parse(raw) as Record<string, unknown>) : {};
			const record: RecordedRequest = {
				method: req.method ?? "",
				url: req.url ?? "",
				body,
			};
			requests.push(record);

			if (handler) {
				handler(record, res);
				return;
			}

			res.writeHead(200, { "Content-Type": "application/json" });
			if (record.url === "/turns") {
				res.end(JSON.stringify({ path: `turns/${requests.length}`, ...body }));
			} else if (record.url === "/turns:flush") {
				res.end(JSON.stringify({ flushed_turns: requests.length - 1, batches: 1, memories_added: 1 }));
			} else {
				res.end(JSON.stringify({ ok: true }));
			}
		});
	});

	await new Promise<void>((resolve) => {
		server.listen(0, "127.0.0.1", () => resolve());
	});
	const address = server.address() as AddressInfo;

	return {
		url: `http://127.0.0.1:${address.port}`,
		requests,
		close: () => new Promise<void>((resolve, reject) => server.close((err) => (err ? reject(err) : resolve()))),
	};
}

function createMockPi() {
	const handlers = new Map<string, Array<(event: unknown, ctx: unknown) => Promise<void> | void>>();
	const pi = {
		on(event: string, handler: (event: unknown, ctx: unknown) => Promise<void> | void) {
			const list = handlers.get(event) ?? [];
			list.push(handler);
			handlers.set(event, list);
			return () => {};
		},
	};
	return {
		pi,
		async emit(event: string, payload: unknown, ctx: unknown) {
			for (const handler of handlers.get(event) ?? []) {
				await handler(payload, ctx);
			}
		},
	};
}

describe("resolveConfig", () => {
	it("uses defaults when env vars are unset", () => {
		const cfg = resolveConfig({});
		assert.equal(cfg.baseUrl, "http://127.0.0.1:8765");
		assert.equal(cfg.userId, "default");
	});

	it("strips trailing slashes and respects LOCAL_MEMORY_* overrides", () => {
		const cfg = resolveConfig({
			LOCAL_MEMORY_URL: "http://127.0.0.1:9999///",
			LOCAL_MEMORY_USER_ID: "yusuke",
			USER: "ignored",
		});
		assert.equal(cfg.baseUrl, "http://127.0.0.1:9999");
		assert.equal(cfg.userId, "yusuke");
	});

	it("falls back to USER when LOCAL_MEMORY_USER_ID is unset", () => {
		const cfg = resolveConfig({ USER: "alice" });
		assert.equal(cfg.userId, "alice");
	});
});

describe("extractTextContent & normalizeTimestamp", () => {
	it("extracts text from strings and content block arrays", () => {
		assert.equal(extractTextContent("  hello world  "), "hello world");
		assert.equal(
			extractTextContent([
				{ type: "thinking", thinking: "internal thought" },
				{ type: "text", text: "First paragraph" },
				{ type: "toolCall", name: "read", arguments: {} },
				{ type: "text", text: "Second paragraph" },
				{ type: "image", data: "abc" },
			]),
			"First paragraph\nSecond paragraph",
		);
		assert.equal(extractTextContent([{ type: "toolCall", name: "bash" }]), "");
	});

	it("normalizes entry ISO timestamps and numeric message timestamps to UTC ISO-8601", () => {
		assert.equal(
			normalizeTimestamp("2026-12-26T21:00:00Z", 1700000000000),
			"2026-12-26T21:00:00.000Z",
		);
		assert.equal(
			normalizeTimestamp(undefined, Date.UTC(2026, 11, 26, 12, 30, 0)),
			"2026-12-26T12:30:00.000Z",
		);
	});
});

describe("extractTurns", () => {
	it("extracts user and assistant messages and skips non-message, tool, and empty entries", () => {
		const entries: SessionEntryLike[] = [
			{
				type: "model_change",
				id: "e0",
				timestamp: "2026-12-26T20:00:00Z",
			},
			{
				type: "message",
				id: "e1",
				timestamp: "2026-12-26T20:01:00Z",
				message: {
					role: "user",
					content: "Help me set up local-memory.",
				},
			},
			{
				type: "message",
				id: "e2",
				timestamp: "2026-12-26T20:01:05Z",
				message: {
					role: "assistant",
					content: [
						{ type: "thinking", thinking: "Let me check files" },
						{ type: "toolCall", name: "read", arguments: { path: "README.md" } },
					],
				},
			},
			{
				type: "message",
				id: "e3",
				timestamp: "2026-12-26T20:01:06Z",
				message: {
					role: "toolResult",
					content: [{ type: "text", text: "README contents" }],
				},
			},
			{
				type: "message",
				id: "e4",
				timestamp: "2026-12-26T20:01:10Z",
				message: {
					role: "assistant",
					content: [
						{ type: "text", text: "I read the README." },
						{ type: "text", text: "Run uv run local-memory serve." },
					],
				},
			},
			{
				type: "message",
				id: "e5",
				message: {
					role: "user",
					content: "   ",
					timestamp: Date.UTC(2026, 11, 26, 20, 2, 0),
				},
			},
			{
				type: "message",
				id: "e6",
				message: {
					role: "user",
					content: [{ type: "text", text: "Thanks!" }],
					timestamp: Date.UTC(2026, 11, 26, 20, 2, 30),
				},
			},
			{
				type: "custom",
				id: "e7",
				timestamp: "2026-12-26T20:03:00Z",
			},
		];

		const turns = extractTurns(entries);
		assert.deepEqual(turns, [
			{
				entryId: "e1",
				role: "user",
				content: "Help me set up local-memory.",
				createTime: "2026-12-26T20:01:00.000Z",
			},
			{
				entryId: "e4",
				role: "assistant",
				content: "I read the README.\nRun uv run local-memory serve.",
				createTime: "2026-12-26T20:01:10.000Z",
			},
			{
				entryId: "e6",
				role: "user",
				content: "Thanks!",
				createTime: "2026-12-26T20:02:30.000Z",
			},
		]);
	});
});

describe("local-memory Pi extension session_shutdown lifecycle", () => {
	it("posts turns with auto_flush=false and calls /turns:flush on session_shutdown", async () => {
		const server = await startMockServer();
		try {
			const warnings: string[] = [];
			const { pi, emit } = createMockPi();
			const ext = createLocalMemoryExtension({
				env: {
					LOCAL_MEMORY_URL: server.url,
					LOCAL_MEMORY_USER_ID: "yusuke",
				},
				logger: { warn: (msg) => warnings.push(msg) },
			});
			ext(pi as never);

			const entries: SessionEntryLike[] = [
				{
					type: "message",
					id: "m1",
					timestamp: "2026-12-26T21:00:00Z",
					message: { role: "user", content: "Remember that I use Pi for coding." },
				},
				{
					type: "message",
					id: "m2",
					timestamp: "2026-12-26T21:00:05Z",
					message: {
						role: "assistant",
						content: [{ type: "text", text: "Got it, I will remember that." }],
					},
				},
			];

			const ctx = {
				sessionManager: {
					getSessionId: () => "sess-123",
					getBranch: () => entries,
				},
			};

			await emit("session_shutdown", { type: "session_shutdown", reason: "quit" }, ctx);

			assert.equal(warnings.length, 0);
			assert.equal(server.requests.length, 3);

			assert.equal(server.requests[0].method, "POST");
			assert.equal(server.requests[0].url, "/turns");
			assert.deepEqual(server.requests[0].body, {
				user_id: "yusuke",
				run_id: "sess-123",
				role: "user",
				content: "Remember that I use Pi for coding.",
				create_time: "2026-12-26T21:00:00.000Z",
				auto_flush: false,
			});

			assert.equal(server.requests[1].method, "POST");
			assert.equal(server.requests[1].url, "/turns");
			assert.deepEqual(server.requests[1].body, {
				user_id: "yusuke",
				run_id: "sess-123",
				role: "assistant",
				content: "Got it, I will remember that.",
				create_time: "2026-12-26T21:00:05.000Z",
				auto_flush: false,
			});

			assert.equal(server.requests[2].method, "POST");
			assert.equal(server.requests[2].url, "/turns:flush");
			assert.deepEqual(server.requests[2].body, {
				user_id: "yusuke",
				run_id: "sess-123",
			});

			// Repeated trigger with same entries should be a no-op
			await emit("session_shutdown", { type: "session_shutdown", reason: "quit" }, ctx);
			assert.equal(server.requests.length, 3);

			// Adding a new turn should only send the new turn + flush
			entries.push({
				type: "message",
				id: "m3",
				timestamp: "2026-12-26T21:01:00Z",
				message: { role: "user", content: "One more thing." },
			});
			await emit("session_shutdown", { type: "session_shutdown", reason: "new" }, ctx);
			assert.equal(server.requests.length, 5);
			assert.equal(server.requests[3].url, "/turns");
			assert.equal(server.requests[3].body.content, "One more thing.");
			assert.equal(server.requests[4].url, "/turns:flush");
		} finally {
			await server.close();
		}
	});

	it("skips indexing when shutdown reason is reload", async () => {
		const server = await startMockServer();
		try {
			const { pi, emit } = createMockPi();
			const ext = createLocalMemoryExtension({
				env: { LOCAL_MEMORY_URL: server.url, LOCAL_MEMORY_USER_ID: "yusuke" },
			});
			ext(pi as never);

			const ctx = {
				sessionManager: {
					getSessionId: () => "sess-reload",
					getBranch: () => [
						{
							type: "message",
							id: "m1",
							timestamp: "2026-12-26T21:00:00Z",
							message: { role: "user", content: "Hello" },
						},
					],
				},
			};

			await emit("session_shutdown", { type: "session_shutdown", reason: "reload" }, ctx);
			assert.equal(server.requests.length, 0);
		} finally {
			await server.close();
		}
	});

	it("fails gracefully without throwing when the local-memory server is unreachable", async () => {
		// Bind and immediately close a server to obtain an unused localhost port
		const server = await startMockServer();
		const unreachableUrl = server.url;
		await server.close();

		const warnings: string[] = [];
		const { pi, emit } = createMockPi();
		const ext = createLocalMemoryExtension({
			env: {
				LOCAL_MEMORY_URL: unreachableUrl,
				LOCAL_MEMORY_USER_ID: "yusuke",
				LOCAL_MEMORY_TURN_TIMEOUT_MS: "1000",
			},
			logger: { warn: (msg) => warnings.push(msg) },
		});
		ext(pi as never);

		const ctx = {
			sessionManager: {
				getSessionId: () => "sess-offline",
				getBranch: () => [
					{
						type: "message",
						id: "m1",
						timestamp: "2026-12-26T21:00:00Z",
						message: { role: "user", content: "Offline message" },
					},
				],
			},
		};

		await assert.doesNotReject(async () => {
			await emit("session_shutdown", { type: "session_shutdown", reason: "quit" }, ctx);
		});
		assert.equal(warnings.length, 1);
		assert.match(warnings[0], /\[local-memory\] Failed to post turn m1/);
	});

	it("fails gracefully on HTTP 500 without calling flush", async () => {
		const server = await startMockServer((_req, res) => {
			res.writeHead(500, { "Content-Type": "application/problem+json" });
			res.end(JSON.stringify({ title: "Internal Error", status: 500, detail: "boom" }));
		});
		try {
			const warnings: string[] = [];
			const { pi, emit } = createMockPi();
			const ext = createLocalMemoryExtension({
				env: { LOCAL_MEMORY_URL: server.url, LOCAL_MEMORY_USER_ID: "yusuke" },
				logger: { warn: (msg) => warnings.push(msg) },
			});
			ext(pi as never);

			const ctx = {
				sessionManager: {
					getSessionId: () => "sess-500",
					getBranch: () => [
						{
							type: "message",
							id: "m1",
							timestamp: "2026-12-26T21:00:00Z",
							message: { role: "user", content: "Hello" },
						},
						{
							type: "message",
							id: "m2",
							timestamp: "2026-12-26T21:00:05Z",
							message: { role: "assistant", content: "World" },
						},
					],
				},
			};

			await emit("session_shutdown", { type: "session_shutdown", reason: "quit" }, ctx);

			// Should stop after the first failed turn and not call /turns:flush
			assert.equal(server.requests.length, 1);
			assert.equal(server.requests[0].url, "/turns");
			assert.equal(warnings.length, 1);
			assert.match(warnings[0], /HTTP 500/);
		} finally {
			await server.close();
		}
	});
});
