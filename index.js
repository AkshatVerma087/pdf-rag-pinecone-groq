import * as dotenv from 'dotenv';
dotenv.config();

import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
import { PineconeStore } from '@langchain/pinecone';

class GeminiEmbeddings768 {
    constructor(baseEmbeddings) {
        this.baseEmbeddings = baseEmbeddings;
    }

    async embedDocuments(texts) {
        const vectors = [];
        for (const text of texts) {
            const vector = await this.baseEmbeddings.embedQuery(text);
            const sliced = vector.slice(0, 768);
            if (!sliced.length) {
                throw new Error('Gemini returned an empty embedding vector for a document.');
            }
            vectors.push(sliced);
        }
        return vectors;
    }

    async embedQuery(text) {
        const vector = await this.baseEmbeddings.embedQuery(text);
        const sliced = vector.slice(0, 768);
        if (!sliced.length) {
            throw new Error('Gemini returned an empty embedding vector for a query.');
        }
        return sliced;
    }
}


async function indexDocument() {

    const PDF_PATH = './dsa.pdf';
    const pdfLoader = new PDFLoader(PDF_PATH);
    const rawDocs = await pdfLoader.load();
    console.log("Document loaded successfully!");

    // chunking the document into smaller pieces
    const textSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
    });
    const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
    console.log("Document chunked successfully!");
    
    // Gemini returns higher-dimensional vectors; we adapt to 768 to match the existing Pinecone index.
    const baseEmbeddings = new GoogleGenerativeAIEmbeddings({
        apiKey: process.env.GEMINI_API_KEY,
        model: 'gemini-embedding-001',
    });
    const embeddings = new GeminiEmbeddings768(baseEmbeddings);
    console.log("Embeddings model initialized successfully!");

    // Test embedding to verify dimensions
    const testEmbedding = await embeddings.embedQuery("test");
    console.log("Test embedding dimension:", testEmbedding.length);

    //Database to store the vector embeddings


    const pinecone = new Pinecone();
    const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);
    console.log("Pinecone index initialized successfully!");


    // langchain (chunking,embeddings,vectorDB) all in one


    await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
        pineconeIndex,
        maxConcurrency: 5,
    });
    console.log("Document indexed successfully!");


    // console.log(chunkedDocs.length);
}

indexDocument();