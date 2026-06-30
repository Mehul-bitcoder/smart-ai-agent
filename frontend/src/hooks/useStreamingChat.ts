import { useState, useCallback } from "react";

interface StreamingMessage {
  type:
    | "thinking"
    | "data_retrieval"
    | "message_chunk"
    | "source"
    | "question"
    | "complete"
    | "error";
  content?: string;
  response?: any;
}

interface UseStreamingChatReturn {
  isStreaming: boolean;
  streamData: {
    thinking: string;
    message: string;
    sources: string[];
    questions: string[];
    complete: boolean;
    error: string | null;
  };
  startStream: (message: string, sessionId?: string) => Promise<void>;
  resetStream: () => void;
}

export const useStreamingChat = (): UseStreamingChatReturn => {
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamData, setStreamData] = useState({
    thinking: "",
    message: "",
    sources: [] as string[],
    questions: [] as string[],
    complete: false,
    error: null as string | null,
  });

  const startStream = useCallback(
    async (message: string, sessionId: string = "default") => {
      setIsStreaming(true);
      setStreamData({
        thinking: "",
        message: "",
        sources: [],
        questions: [],
        complete: false,
        error: null,
      });

      try {
        const response = await fetch(
          "http://127.0.0.1:8000/api/v1/conversational-chat-stream",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
            },
            body: JSON.stringify({
              message,
              session_id: sessionId,
            }),
          }
        );

        if (!response.ok) {
          throw new Error(`HTTP error! status: ${response.status}`);
        }

        const reader = response.body?.getReader();
        if (!reader) {
          throw new Error("No response body reader available");
        }

        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();

          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const line of lines) {
            if (line.startsWith("data: ")) {
              try {
                const data: StreamingMessage = JSON.parse(line.slice(6));

                switch (data.type) {
                  case "thinking":
                    setStreamData((prev) => ({
                      ...prev,
                      thinking: data.content || "",
                    }));
                    break;
                  case "data_retrieval":
                    setStreamData((prev) => ({
                      ...prev,
                      thinking: data.content || "",
                    }));
                    break;
                  case "message_chunk":
                    setStreamData((prev) => ({
                      ...prev,
                      message: prev.message + (data.content || ""),
                    }));
                    break;
                  case "source":
                    setStreamData((prev) => ({
                      ...prev,
                      sources: [...prev.sources, data.content || ""],
                    }));
                    break;
                  case "question":
                    setStreamData((prev) => ({
                      ...prev,
                      questions: [...prev.questions, data.content || ""],
                    }));
                    break;
                  case "complete":
                    setStreamData((prev) => ({ ...prev, complete: true }));
                    break;
                  case "error":
                    setStreamData((prev) => ({
                      ...prev,
                      error: data.content || "Unknown error",
                    }));
                    break;
                }
              } catch (e) {
                console.error("Error parsing streaming data:", e);
              }
            }
          }
        }
      } catch (error) {
        console.error("Streaming error:", error);
        setStreamData((prev) => ({
          ...prev,
          error: error instanceof Error ? error.message : "Unknown error",
        }));
      } finally {
        setIsStreaming(false);
      }
    },
    []
  );

  const resetStream = useCallback(() => {
    setStreamData({
      thinking: "",
      message: "",
      sources: [],
      questions: [],
      complete: false,
      error: null,
    });
    setIsStreaming(false);
  }, []);

  return {
    isStreaming,
    streamData,
    startStream,
    resetStream,
  };
};
