

import { GoogleGenAI, Type, GenerateContentResponse } from "@google/genai";
import { BoardStyle, GeneratedQuestion } from '../types';
import { MASTER_PROMPT_TEMPLATE, BOARD_STYLE_INSTRUCTIONS_MAP, FLASHCARD_PROMPT_TEMPLATE } from '../constants';

// Lazily initialize the AI client to handle a potential missing API key gracefully.
let ai: GoogleGenAI | null = null;

function getAiClient(): GoogleGenAI {
    if (ai) {
        return ai;
    }
    // This check is crucial and aligned with the project's requirements to use environment variables.
    if (!process.env.API_KEY) {
        console.error("API key for Gemini is not configured.");
        // This specific error message will be displayed to the user.
        throw new Error("Chave de API do Google não foi configurada. O administrador do aplicativo precisa definir a variável de ambiente API_KEY.");
    }
    ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
    return ai;
}


const getResponseSchema = (boardStyle: BoardStyle) => {
    const properties: any = {
        question_text: {
            type: Type.STRING,
            description: 'O enunciado completo da questão.',
        },
        correct_answer: {
            type: Type.STRING,
            description: boardStyle === BoardStyle.CEBRASPE 
                ? "A resposta correta, que deve ser 'Certo' ou 'Errado'."
                : 'A letra da alternativa correta (e.g., "A", "B").',
        },
        justification_anchor: {
            type: Type.STRING,
            description: 'O trecho exato e contínuo do texto original que justifica a resposta.',
        },
    };

    if (boardStyle !== BoardStyle.CEBRASPE) {
        properties.options = {
            type: Type.OBJECT,
            description: 'Um objeto com as alternativas de múltipla escolha.',
            properties: {
                A: { type: Type.STRING },
                B: { type: Type.STRING },
                C: { type: Type.STRING },
                D: { type: Type.STRING },
                E: { type: Type.STRING },
            }
        };
    }
    
    return {
        type: Type.ARRAY,
        items: {
            type: Type.OBJECT,
            properties: properties,
        },
    };
};

export const generateQuestions = async (
    pageContent: string,
    boardStyle: BoardStyle,
    numQuestions: number,
    existingQuestions: GeneratedQuestion[] = []
): Promise<GeneratedQuestion[]> => {
    
    try {
        const client = getAiClient();
        const boardInstructions = BOARD_STYLE_INSTRUCTIONS_MAP[boardStyle];

        const existingQuestionsSection = existingQuestions.length > 0
            ? `<existing_questions>
A seguir estão os enunciados de questões que já foram geradas para este texto. Crie questões completamente novas e diferentes destas. Não repita os mesmos conceitos ou abordagens.
${JSON.stringify(existingQuestions.map(q => q.question_text))}
</existing_questions>`
            : '';
        
        const prompt = MASTER_PROMPT_TEMPLATE
            .replace('{{BOARD_STYLE_INSTRUCTIONS}}', boardInstructions)
            .replace('{{EXISTING_QUESTIONS_SECTION}}', existingQuestionsSection)
            .replace('{{PAGE_CONTENT}}', pageContent)
            .replace(/{{NUM_QUESTIONS}}/g, String(numQuestions));

        const response: GenerateContentResponse = await client.models.generateContent({
            model: 'gemini-2.5-flash',
            contents: prompt,
            config: {
                responseMimeType: "application/json",
                responseSchema: getResponseSchema(boardStyle),
                temperature: 0.4, // Slightly increased for more variety in regeneration
                topK: 40,
                topP: 0.95,
            }
        });

        const jsonText = response.text.trim();
        const generatedQuestions = JSON.parse(jsonText);
        
        if (!Array.isArray(generatedQuestions)) {
            throw new Error("A API não retornou um array JSON válido.");
        }

        return generatedQuestions as GeneratedQuestion[];

    } catch (error) {
        console.error("Erro ao gerar questões:", error);
        let errorMessage = "Ocorreu um erro desconhecido ao gerar as questões.";
        if (error instanceof Error) {
            errorMessage = error.message;
        }
        throw new Error(`Falha ao gerar questões. Motivo: ${errorMessage}`);
    }
};

export const generateFlashcard = async (
    questionText: string,
    justificationAnchor: string
): Promise<{ front: string; back:string }> => {
    
    try {
        const client = getAiClient();
        const prompt = FLASHCARD_PROMPT_TEMPLATE
            .replace('{{QUESTION_TEXT}}', questionText)
            .replace('{{JUSTIFICATION_ANCHOR}}', justificationAnchor);

        const schema = {
            type: Type.OBJECT,
            properties: {
                front: { type: Type.STRING, description: "A frente do flashcard (pergunta)." },
                back: { type: Type.STRING, description: "O verso do flashcard (resposta)." }
            },
            required: ["front", "back"]
        };

        const response: GenerateContentResponse = await client.models.generateContent({
            model: 'gemini-2.5-flash',
            contents: prompt,
            config: {
                responseMimeType: "application/json",
                responseSchema: schema,
                temperature: 0.2,
            }
        });

        const jsonText = response.text.trim();
        const flashcardData = JSON.parse(jsonText);

        if (!flashcardData.front || !flashcardData.back) {
            throw new Error("A API não retornou um flashcard com 'front' e 'back'.");
        }

        return flashcardData as { front: string; back: string };

    } catch (error) {
        console.error("Erro ao gerar flashcard:", error);
        let errorMessage = "Ocorreu um erro desconhecido ao gerar o flashcard.";
        if (error instanceof Error) {
            errorMessage = error.message;
        }
        throw new Error(`Falha ao gerar flashcard. Motivo: ${errorMessage}`);
    }
};