import * as dotenv from 'dotenv';
dotenv.config();

import readlineSync from 'readline-sync';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
 
class GeminiEmbeddings768 {
    constructor(baseEmbeddings) {
        this.baseEmbeddings = baseEmbeddings;
    }

    async embedQuery(text) {
        const vector = await this.baseEmbeddings.embedQuery(text);
        const sliced = vector.slice(0, 768);
        if (!sliced.length) {
            throw new Error('Gemini returned an empty embedding vector for the query.');
        }
        return sliced;
    }
}

function buildFallbackAnswer(matches) {
    const snippets = (matches || [])
        .map((m) => m?.metadata?.text)
        .filter(Boolean)
        .slice(0, 3)
        .map((text, idx) => `Source ${idx + 1}: ${String(text).slice(0, 450)}...`)
        .join('\n\n');

    if (!snippets) {
        return 'I found no usable context in Pinecone for this question.';
    }

    return `Groq generation is currently unavailable or rate-limited.\n\nRelevant content from your indexed document:\n\n${snippets}`;
}

async function generateWithGroq(question, context) {
    if (!process.env.GROQ_API_KEY) {
        throw new Error('Missing GROQ_API_KEY in .env');
    }

    const response = await fetch('https://api.groq.com/openai/v1/chat/completions', {
        method: 'POST',
        headers: {
            Authorization: `Bearer ${process.env.GROQ_API_KEY}`,
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            model: process.env.GROQ_MODEL || 'llama-3.1-8b-instant',
            temperature: 0.2,
            messages: [
                {
                    role: 'system',
                    content: 'You are a Data Structure and Algorithm expert. Answer only from the provided context. If not found in context, say: "I could not find the answer in the provided document."',
                },
                {
                    role: 'user',
                    content: `Context:\n${context}\n\nQuestion: ${question}`,
                },
            ],
        }),
    });

    const data = await response.json();

    if (!response.ok) {
        const message = data?.error?.message || `Groq request failed with status ${response.status}`;
        throw new Error(message);
    }

    return data?.choices?.[0]?.message?.content?.trim() || 'I could not generate an answer right now.';
}

async function chatting(question) {
    const baseEmbeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GEMINI_API_KEY,
        model: 'gemini-embedding-001',
    });
    const embeddings = new GeminiEmbeddings768(baseEmbeddings);

    const queryVector = await embeddings.embedQuery(question);

    const pinecone = new Pinecone();
    const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

    const searchResults = await pineconeIndex.query({
        vector: queryVector,
        topK: 10,
        includeMetadata: true,
    });

    const context = (searchResults.matches || [])
        .map((match) => match?.metadata?.text)
        .filter(Boolean)
        .join('\n\n---\n\n');

    let responseText = '';
    try {
        responseText = await generateWithGroq(question, context);
    } catch (error) {
        console.log(`Groq error: ${error?.message || 'Unknown error'}`);
        responseText = buildFallbackAnswer(searchResults.matches);
    }

    console.log('\n');
    console.log(responseText);
}

async function main() {
    const oneShotQuestion = process.argv.slice(2).join(' ').trim();
    if (oneShotQuestion) {
        await chatting(oneShotQuestion);
        return;
    }

    while (true) {
        const userProblem = readlineSync.question('Ask me anything--> ');
        if (!userProblem || userProblem.trim().toLowerCase() === 'exit') {
            break;
        }
        await chatting(userProblem);
    }
}

main().catch((error) => {
    console.error('Query failed:', error.message);
    process.exit(1);
});