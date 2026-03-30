import dotenv from "dotenv";
import fs from "fs";
import http from "http";
import https from "https";
import path from "path";
import readline from "readline";
import OpenAI from "openai";
import { QdrantClient } from "@qdrant/js-client-rest";
import { SocksProxyAgent } from "socks-proxy-agent";
import mammoth from "mammoth";
import TurndownService from "turndown";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

// ─── Config ────────────────────────────────────────────────────────────────

dotenv.config();
dotenv.config({ path: `.env.local`, override: true });

const OPENAI_API_KEY = process.env.OPENAI_API_KEY!;
const OPENAI_BASE_URL = process.env.OPENAI_BASE_URL!;
const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL!;
const COMPLETION_MODEL = process.env.COMPLETION_MODEL ?? "gpt-4o-mini";
const QDRANT_URL = process.env.QDRANT_URL!;
const COLLECTION_NAME = process.env.QDRANT_COLLECTION_NAME!;
const PROXY_URL = process.env.PROXY ?? null; // e.g. socks5://user:pass@host:1080

const VECTOR_SIZE = 1536; // text-embedding-3-small dimensions
const CHUNK_SIZE = 1500;
const CHUNK_OVERLAP = 200;
const EMBEDDING_CONCURRENCY = 10; // how many embeddings to request in parallel
const SEARCH_LIMIT = 5;           // top-K results to retrieve from Qdrant

const SUPPORTED_EXTENSIONS = [".docx", ".md"];

// ─── Proxy Setup ───────────────────────────────────────────────────────────

/**
 * When PROXY is set, we create a SocksProxyAgent and install it as the global
 * Node.js http/https agent. This transparently covers ALL outbound TCP
 * connections made via http/https (Qdrant REST client, OpenAI SDK, etc.).
 *
 * The agent is also passed explicitly to the OpenAI constructor so that the
 * SDK uses it even if it bypasses the global agent internally.
 */
let socksAgent: SocksProxyAgent | undefined;

if (PROXY_URL) {
  try {
    new URL(PROXY_URL); // validate the URL is well-formed
    socksAgent = new SocksProxyAgent(PROXY_URL);

    // Patch global agents — covers Qdrant and any other http/https call
    http.globalAgent  = socksAgent as unknown as http.Agent;
    https.globalAgent = socksAgent as unknown as https.Agent;

    const masked = PROXY_URL.replace(/:\/\/(.+?)@/, "://<credentials>@");
    console.log(`\u{1F310} SOCKS5 proxy enabled: ${masked}`);
  } catch {
    console.error(`\u274C Invalid PROXY URL: "${PROXY_URL}" — proxy will not be used.`);
    socksAgent = undefined;
  }
}

// ─── Clients ───────────────────────────────────────────────────────────────

const openai = new OpenAI({
  apiKey: OPENAI_API_KEY,
  baseURL: OPENAI_BASE_URL,
  // Pass the agent explicitly so the SDK uses it regardless of its internal
  // fetch implementation (httpAgent covers Node.js http.request calls)
  ...(socksAgent && { httpAgent: socksAgent }),
  defaultHeaders: {
    "HTTP-Referer": "http://localhost",
    "X-Title": "QDrant Embeddings Pipeline",
  },
});

const qdrant = new QdrantClient({ url: QDRANT_URL });
const turndown = new TurndownService();

// ─── Types ─────────────────────────────────────────────────────────────────

interface DocumentChunk {
  id: number;
  text: string;
  source: string;
}

interface RetrievedChunk {
  text: string;
  source: string;
  score: number;
}

// ─── Concurrency Utility ───────────────────────────────────────────────────

async function runBatched<T, R>(
  factory: (item: T) => Promise<R>,
  items: T[],
  options?: { concurrent?: number }
): Promise<R[]> {
  const batchSize = options?.concurrent ?? 1;
  const results: R[] = [];

  for (let i = 0; i < items.length; i += batchSize) {
    const batch = items.slice(i, i + batchSize);
    const batchResults = await Promise.all(batch.map(factory));
    results.push(...batchResults);
  }

  return results;
}

// ─── Embedding ─────────────────────────────────────────────────────────────

async function generateEmbedding(text: string): Promise<number[]> {
  const response = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: text,
  });
  return response.data[0].embedding;
}

// ─── Retrieval ─────────────────────────────────────────────────────────────

async function retrieveChunks(query: string): Promise<RetrievedChunk[]> {
  const queryVector = await generateEmbedding(query);

  const searchResults = await qdrant.search(COLLECTION_NAME, {
    vector: queryVector,
    limit: SEARCH_LIMIT,
    with_payload: true,
  });

  return searchResults.map((result) => ({
    text: result.payload?.text as string,
    source: result.payload?.source as string,
    score: result.score,
  }));
}

// ─── Generation ────────────────────────────────────────────────────────────

/**
 * Builds a prompt from retrieved chunks and calls the completion model.
 * Streams the answer to stdout and returns the full text.
 */
async function generateAnswer(
  query: string,
  chunks: RetrievedChunk[]
): Promise<string> {
  const context = chunks
    .map(
      (chunk, i) =>
        `[${i + 1}] (source: ${chunk.source}, score: ${chunk.score.toFixed(4)})\n${chunk.text}`
    )
    .join("\n\n---\n\n");

  const systemPrompt = `You are a helpful assistant that answers questions strictly based on \
the provided context excerpts. If the context does not contain enough information to answer, \
say so explicitly. Do not invent facts. Cite the excerpt numbers ([1], [2], …) where relevant.`;

  const userPrompt = `Context:\n${context}\n\nQuestion: ${query}`;

  console.log(`\n🤖 Generating answer with model "${COMPLETION_MODEL}"...\n`);

  // Stream the response so the user sees output incrementally
  const stream = await openai.chat.completions.create({
    model: COMPLETION_MODEL,
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
    stream: true,
  });

  let fullText = "";

  for await (const chunk of stream) {
    const delta = chunk.choices[0]?.delta?.content ?? "";
    process.stdout.write(delta);
    fullText += delta;
  }

  process.stdout.write("\n");
  return fullText;
}

// ─── QDrant ────────────────────────────────────────────────────────────────

async function ensureCollection(): Promise<void> {
  const collectionsResponse = await qdrant.getCollections();
  const exists = collectionsResponse.collections.some(
    (c) => c.name === COLLECTION_NAME
  );

  if (!exists) {
    console.log(`Creating collection "${COLLECTION_NAME}"...`);
    await qdrant.createCollection(COLLECTION_NAME, {
      vectors: { size: VECTOR_SIZE, distance: "Cosine" },
    });
    console.log("Collection created.");
  } else {
    console.log(`Collection "${COLLECTION_NAME}" already exists.`);
  }
}

// ─── Index Mode ────────────────────────────────────────────────────────────

async function indexDocuments(): Promise<void> {
  const dataDir = path.resolve("data");

  if (!fs.existsSync(dataDir)) {
    console.error(`Data directory not found: ${dataDir}`);
    process.exit(1);
  }

  const files = fs
    .readdirSync(dataDir)
    .filter((fileName) =>
      SUPPORTED_EXTENSIONS.includes(path.extname(fileName).toLowerCase())
    )
    .map((fileName) => path.join(dataDir, fileName));

  if (files.length === 0) {
    console.error(
      `No supported files (${SUPPORTED_EXTENSIONS.join(", ")}) found in ${dataDir}`
    );
    process.exit(1);
  }

  await ensureCollection();

  const markdownSplitter = RecursiveCharacterTextSplitter.fromLanguage("markdown", {
    chunkSize: CHUNK_SIZE,
    chunkOverlap: CHUNK_OVERLAP,
  });

  // ── Step 1: Read and chunk all files ──────────────────────────────────────

  const allChunks: DocumentChunk[] = [];

  for (const filePath of files) {
    const fileName = path.basename(filePath);
    const ext = path.extname(filePath).toLowerCase();
    console.log(`\n📄 Processing: ${fileName}`);

    let markdown: string;

    if (ext === ".docx") {
      const buffer = fs.readFileSync(filePath);
      const { value: html, messages } = await mammoth.convertToHtml({ buffer });
      messages.forEach((m) => console.warn(`[mammoth] ${m.type}: ${m.message}`));
      markdown = turndown.turndown(html);
    } else {
      markdown = fs.readFileSync(filePath, "utf-8");
    }

    console.log(`   Extracted ${markdown.length} characters of markdown.`);

    const langchainDocs = await markdownSplitter.createDocuments([markdown]);
    console.log(`   Split into ${langchainDocs.length} chunks.`);

    const fileChunks: DocumentChunk[] = langchainDocs.map((doc, index) => ({
      id: allChunks.length + index,
      text: doc.pageContent,
      source: fileName,
    }));

    allChunks.push(...fileChunks);
  }

  // ── Step 2: Embed all chunks ───────────────────────────────────────────────

  console.log(
    `\n🔢 Generating embeddings for ${allChunks.length} chunks` +
      ` (${EMBEDDING_CONCURRENCY} at a time)...`
  );

  const embeddedChunks = await runBatched(
    async (chunk: DocumentChunk) => {
      console.log(`  Embedding chunk #${chunk.id + 1} from "${chunk.source}"...`);
      const vector = await generateEmbedding(chunk.text);
      return { chunk, vector };
    },
    allChunks,
    { concurrent: EMBEDDING_CONCURRENCY }
  );

  // ── Step 3: Upsert into QDrant ────────────────────────────────────────────

  console.log(`\n📦 Upserting ${embeddedChunks.length} points into QDrant...`);

  await qdrant.upsert(COLLECTION_NAME, {
    wait: true,
    points: embeddedChunks.map(({ chunk, vector }) => ({
      id: chunk.id,
      vector,
      payload: { text: chunk.text, source: chunk.source },
    })),
  });

  console.log("\n✅ Indexing complete!");
}

// ─── Query Mode (similarity search only) ──────────────────────────────────

async function queryLoop(): Promise<void> {
  await ensureCollection();

  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  const prompt = (q: string): Promise<string> =>
    new Promise((resolve) => rl.question(q, resolve));

  console.log('\n🔍 Query mode (similarity search). Type "exit" to quit.\n');

  while (true) {
    const userQuery = await prompt("Your query: ");
    if (userQuery.trim().toLowerCase() === "exit") {
      console.log("Bye!");
      rl.close();
      break;
    }
    if (!userQuery.trim()) continue;

    const chunks = await retrieveChunks(userQuery);

    if (chunks.length === 0) {
      console.log("No results found.\n");
      continue;
    }

    chunks.forEach((chunk, index) => {
      console.log(`─── Result ${index + 1} (score: ${chunk.score.toFixed(4)}) ──────────`);
      console.log(`Source : ${chunk.source}`);
      console.log(`Text   : ${chunk.text.slice(0, 300)}${chunk.text.length > 300 ? "…" : ""}`);
      console.log();
    });
  }
}

// ─── RAG Mode (retrieval + generation) ────────────────────────────────────

async function ragLoop(): Promise<void> {
  await ensureCollection();

  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  const prompt = (q: string): Promise<string> =>
    new Promise((resolve) => rl.question(q, resolve));

  console.log(
    `\n💬 RAG mode (retrieve → generate with "${COMPLETION_MODEL}"). Type "exit" to quit.\n`
  );

  while (true) {
    const userQuery = await prompt("Your question: ");
    if (userQuery.trim().toLowerCase() === "exit") {
      console.log("Bye!");
      rl.close();
      break;
    }
    if (!userQuery.trim()) continue;

    // 1. Retrieve relevant chunks
    console.log("\n🔎 Retrieving relevant chunks...");
    const chunks = await retrieveChunks(userQuery);

    if (chunks.length === 0) {
      console.log("No relevant documents found. Cannot generate an answer.\n");
      continue;
    }

    console.log(`   Found ${chunks.length} chunk(s):`);
    chunks.forEach((c, i) =>
      console.log(`   [${i + 1}] ${c.source} (score: ${c.score.toFixed(4)})`)
    );

    // 2. Generate answer from context
    await generateAnswer(userQuery, chunks);
    console.log();
  }
}

// ─── Entry Point ───────────────────────────────────────────────────────────

async function main(): Promise<void> {
  const args = process.argv.slice(2);

  if (args.includes("--index")) {
    await indexDocuments();
  } else if (args.includes("--query")) {
    await queryLoop();
  } else if (args.includes("--rag")) {
    await ragLoop();
  } else {
    console.log("Usage:");
    console.log("  npm run index-docs  — parse docx/md files, embed chunks, store in QDrant");
    console.log("  npm run query       — interactive similarity search (raw results)");
    console.log("  npm run rag         — interactive RAG: retrieve context → generate answer");
  }
}

main().catch((error) => {
  console.error("Fatal error:", error);
  process.exit(1);
});
