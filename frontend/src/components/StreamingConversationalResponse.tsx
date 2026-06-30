import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Brain, MessageCircle, Lightbulb } from "lucide-react";

interface ConversationalResponseProps {
  data: {
    message: string;
    follow_up_questions: string[];
    thinking: string;
    confidence: number;
    sources_used: string[];
    conversation_context: {
      current_topic?: string;
      user_preferences?: any;
      clarification_needed?: boolean;
    };
  };
  onQuestionClick?: (question: string) => void;
}

// Helper: render message with simple list detection (1) .. 2) .. or bullet markers)
const renderStructuredMessage = (message: string) => {
  if (!message) return null;

  const trimmed = message.trim();
  const hasNumbered = /(\b1\)\s+.+\b2\)\s+)/.test(trimmed);
  const hasBullets = /\n\s*[-•]\s+/.test(trimmed);

  if (hasNumbered) {
    // Split on N) pattern; keep preamble before first 1)
    const firstIdx = trimmed.indexOf("1) ");
    const preamble = firstIdx > 0 ? trimmed.slice(0, firstIdx).trim() : "";
    const listPart = trimmed.slice(firstIdx);
    const items = listPart
      .split(/\s*\d+\)\s+/)
      .filter(Boolean)
      .map((s) => s.replace(/\s*(?:\.|;|,)$/g, "").trim());

    return (
      <div className="space-y-2">
        {preamble && (
          <div className="text-[15px] leading-relaxed text-gray-800 dark:text-gray-200">
            {preamble}
          </div>
        )}
        <ol className="list-decimal ml-6 space-y-1 text-[15px] text-gray-800 dark:text-gray-200">
          {items.map((it, i) => (
            <li key={i}>{it}</li>
          ))}
        </ol>
      </div>
    );
  }

  if (hasBullets) {
    const parts = trimmed.split(/\n\s*[-•]\s+/).filter(Boolean);
    return (
      <ul className="list-disc ml-6 space-y-1 text-[15px] text-gray-800 dark:text-gray-200">
        {parts.map((p, i) => (
          <li key={i}>{p.trim()}</li>
        ))}
      </ul>
    );
  }

  // Fallback plain text
  return (
    <div className="text-[15px] leading-relaxed text-gray-800 dark:text-gray-200 whitespace-pre-wrap">
      {trimmed}
    </div>
  );
};

const ConversationalResponse: React.FC<ConversationalResponseProps> = ({
  data,
  onQuestionClick,
}) => {
  const [showDetails, setShowDetails] = useState(false);

  const confidencePct = Math.round((data.confidence || 0) * 100);
  const confidenceColor =
    confidencePct >= 80
      ? "bg-green-100 text-green-700"
      : confidencePct >= 60
      ? "bg-yellow-100 text-yellow-700"
      : "bg-red-100 text-red-700";

  return (
    <div className="space-y-4">
      {/* Main Response with compact confidence */}
      <div className="relative">
        <div
          className={`absolute right-0 -top-2 px-2 py-0.5 rounded-md text-[10px] ${confidenceColor}`}
        >
          {confidencePct}%
        </div>
        {renderStructuredMessage(data.message)}
      </div>

      {/* Follow-up Questions as Chips */}
      {data.follow_up_questions && data.follow_up_questions.length > 0 && (
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          className="space-y-2"
        >
          <div className="flex items-center gap-2 text-sm font-medium text-gray-600 dark:text-gray-400">
            <MessageCircle className="w-4 h-4" />
            <span>Follow-ups</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {data.follow_up_questions.map((question, index) => (
              <button
                key={index}
                onClick={() => onQuestionClick?.(question)}
                className="px-3 py-1.5 bg-blue-50 dark:bg-blue-900/20 text-blue-700 dark:text-blue-300 rounded-full text-xs font-medium hover:bg-blue-100 dark:hover:bg-blue-900/30 border border-blue-200 dark:border-blue-800"
              >
                {question}
              </button>
            ))}
          </div>
        </motion.div>
      )}

      {/* Details (Thinking + Sources) */}
      {(data.thinking ||
        (data.sources_used && data.sources_used.length > 0)) && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="border border-gray-200 dark:border-gray-700 rounded-lg overflow-hidden"
        >
          <button
            onClick={() => setShowDetails(!showDetails)}
            className="w-full px-4 py-2.5 bg-gray-50 dark:bg-gray-800/50 hover:bg-gray-100 dark:hover:bg-gray-800 transition-colors flex items-center justify-between text-sm font-medium text-gray-700 dark:text-gray-300"
          >
            <div className="flex items-center gap-2">
              <Brain className="w-4 h-4 text-purple-500" />
              <span>Details</span>
            </div>
            <svg
              className={`w-4 h-4 transition-transform ${
                showDetails ? "rotate-180" : ""
              }`}
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M19 9l-7 7-7-7"
              />
            </svg>
          </button>
          <AnimatePresence>
            {showDetails && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={{ duration: 0.25 }}
              >
                {data.thinking && (
                  <div className="px-4 py-3 text-sm text-gray-600 dark:text-gray-400 whitespace-pre-wrap border-t border-gray-200 dark:border-gray-700">
                    {data.thinking}
                  </div>
                )}
                {data.sources_used && data.sources_used.length > 0 && (
                  <div className="px-4 py-3 text-sm text-gray-600 dark:text-gray-400 border-t border-gray-200 dark:border-gray-700">
                    <div className="flex items-center gap-2 mb-2">
                      <Lightbulb className="w-4 h-4 text-orange-500" />
                      <span>Sources Used ({data.sources_used.length})</span>
                    </div>
                    <ul className="list-disc ml-5 space-y-1">
                      {data.sources_used.map((s, i) => (
                        <li key={i} className="truncate">
                          {s}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      )}
    </div>
  );
};

export default ConversationalResponse;
