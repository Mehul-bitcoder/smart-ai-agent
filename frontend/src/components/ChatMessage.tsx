import React from "react";
import { AIResponse } from "../types/ai-response";

// Define the Message interface to match what's used in App.tsx
interface ProductResponseData {
  type: string;
  summary: string;
  products: any[];
}

interface ProductDetailData {
  type: string;
  product_name: string;
  details: Record<string, string>;
  message: string;
}

interface CategoryNotFoundData {
  type: string;
  requested_category: string;
  available_categories: string[];
}

interface BudgetConstraintData {
  type: string;
  category: string;
  requested_budget: string;
  message: string;
}

interface CategoryListData {
  type: string;
  categories: string[];
  message: string;
}

interface TextResponseData {
  type: string;
  message: string;
}

interface Message {
  id: string;
  content:
    | string
    | ProductResponseData
    | ProductDetailData
    | CategoryNotFoundData
    | BudgetConstraintData
    | CategoryListData
    | TextResponseData
    | string[];
  sender: "user" | "ai";
  timestamp: Date;
  userQuery?: string;
}

interface ChatMessageProps {
  message: Message;
  onCategoryClick?: (category: string) => void;
  onActionClick?: (action: string) => void;
  onFollowUpClick?: (question: string) => void;
}

const ChatMessage: React.FC<ChatMessageProps> = ({
  message,
  onCategoryClick,
  onActionClick,
  onFollowUpClick,
}) => {
  const isUser = message.sender === "user";

  const formatTime = (date: Date) => {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  };

  // Helper function to extract text content from different message types
  const getMessageText = (): string => {
    if (typeof message.content === "string") {
      return message.content;
    } else if (Array.isArray(message.content)) {
      return message.content.join(", ");
    } else if (
      typeof message.content === "object" &&
      message.content !== null
    ) {
      if ("message" in message.content) {
        return message.content.message;
      } else if ("summary" in message.content) {
        return message.content.summary;
      }
    }
    return "Message received";
  };

  if (isUser) {
    // User message - simple text display
    return (
      <div className="flex justify-end mb-4">
        <div className="bg-blue-600 text-white rounded-lg px-4 py-2 max-w-xs lg:max-w-md">
          <p className="text-sm">{getMessageText()}</p>
          <p className="text-xs opacity-75 mt-1">
            {formatTime(message.timestamp)}
          </p>
        </div>
      </div>
    );
  }

  // AI message - check if we have structured response or fallback to text
  if (
    typeof message.content === "object" &&
    message.content !== null &&
    "type" in message.content
  ) {
    const contentType = message.content.type;

    // Handle different content types
    if (contentType === "knowledge_blog") {
      const content = message.content as any;
      return (
        <div className="flex justify-start mb-4">
          <div className="bg-gradient-to-r from-blue-50 to-indigo-50 rounded-lg px-4 py-2 max-w-4xl w-full border-l-4 border-blue-500">
            <div className="mb-4">
              <div className="flex items-center mb-3">
                <div className="w-8 h-8 bg-blue-500 rounded-full flex items-center justify-center mr-3">
                  <svg
                    className="w-5 h-5 text-white"
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"
                    />
                  </svg>
                </div>
                <h3 className="text-lg font-semibold text-blue-800">
                  💡 Design Tips & Knowledge
                </h3>
              </div>

              {/* Main Message */}
              <div className="prose prose-sm max-w-none mb-4">
                <div className="text-gray-800 leading-relaxed whitespace-pre-line">
                  {getMessageText()}
                </div>
              </div>

              {/* Tips Section */}
              {content.tips && content.tips.length > 0 && (
                <div className="mb-4">
                  <h4 className="text-md font-semibold text-blue-700 mb-2">
                    💡 Key Tips:
                  </h4>
                  <div className="grid gap-2 md:grid-cols-2">
                    {content.tips.map((tip: any, index: number) => (
                      <div key={index} className="flex items-start">
                        <span className="w-5 h-5 bg-blue-200 rounded-full flex items-center justify-center mr-2 mt-0.5 text-xs text-blue-700 font-semibold">
                          {index + 1}
                        </span>
                        <div className="flex-1">
                          <h5 className="text-sm font-semibold text-gray-800 mb-1">
                            {tip.title}
                          </h5>
                          <p className="text-xs text-gray-600 mb-2">
                            {tip.description}
                          </p>
                          <div className="flex gap-2">
                            <span className="text-xs bg-blue-100 text-blue-700 px-2 py-1 rounded">
                              {tip.difficulty}
                            </span>
                            <span className="text-xs bg-green-100 text-green-700 px-2 py-1 rounded">
                              {tip.time_estimate}
                            </span>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Suggested Actions */}
              {content.suggested_actions &&
                content.suggested_actions.length > 0 && (
                  <div className="mb-4">
                    <h4 className="text-md font-semibold text-blue-700 mb-2">
                      🚀 Suggested Actions:
                    </h4>
                    <div className="flex flex-wrap gap-2">
                      {content.suggested_actions.map(
                        (action: string, index: number) => (
                          <button
                            key={index}
                            onClick={() => onActionClick?.(action)}
                            className="px-3 py-1 bg-blue-100 hover:bg-blue-200 text-blue-700 text-xs rounded-full transition-colors"
                          >
                            {action}
                          </button>
                        )
                      )}
                    </div>
                  </div>
                )}

              {/* Follow-up Questions */}
              {content.follow_up_questions &&
                content.follow_up_questions.length > 0 && (
                  <div className="mb-4">
                    <h4 className="text-md font-semibold text-blue-700 mb-2">
                      ❓ Follow-up Questions:
                    </h4>
                    <div className="flex flex-wrap gap-2">
                      {content.follow_up_questions.map(
                        (question: string, index: number) => (
                          <button
                            key={index}
                            onClick={() => onFollowUpClick?.(question)}
                            className="px-3 py-1 bg-indigo-100 hover:bg-indigo-200 text-indigo-700 text-xs rounded-full transition-colors"
                          >
                            {question}
                          </button>
                        )
                      )}
                    </div>
                  </div>
                )}

              {/* Knowledge Source */}
              {content.knowledge_source && (
                <div className="mt-3 p-2 bg-blue-100 rounded text-xs text-blue-700">
                  <strong>Source:</strong> {content.knowledge_source}
                </div>
              )}
            </div>
            <p className="text-xs text-blue-600 mt-2">
              {formatTime(message.timestamp)}
            </p>
          </div>
        </div>
      );
    }

    if (contentType === "product_suggestion") {
      return (
        <div className="flex justify-start mb-4">
          <div className="bg-gray-100 rounded-lg px-4 py-2 max-w-4xl w-full">
            <div className="mb-4">
              <h3 className="text-lg font-semibold text-gray-800 mb-2">
                Product Recommendations
              </h3>
              <p className="text-gray-700 mb-4">{getMessageText()}</p>
              {/* Add product rendering logic here if needed */}
            </div>
            <p className="text-xs text-gray-500 mt-2">
              {formatTime(message.timestamp)}
            </p>
          </div>
        </div>
      );
    }

    if (contentType === "category_not_found") {
      return (
        <div className="flex justify-start mb-4">
          <div className="bg-gray-100 rounded-lg px-4 py-2 max-w-4xl w-full">
            <div className="mb-4">
              <h3 className="text-lg font-semibold text-gray-800 mb-2">
                Category Not Found
              </h3>
              <p className="text-gray-700 mb-4">{getMessageText()}</p>
              {/* Add category suggestions if needed */}
            </div>
            <p className="text-xs text-gray-500 mt-2">
              {formatTime(message.timestamp)}
            </p>
          </div>
        </div>
      );
    }
  }

  // Fallback for simple text responses
  return (
    <div className="flex justify-start mb-4">
      <div className="bg-gray-100 rounded-lg px-4 py-2 max-w-xs lg:max-w-md">
        <p className="text-sm">{getMessageText()}</p>
        <p className="text-xs text-gray-500 mt-1">
          {formatTime(message.timestamp)}
        </p>
      </div>
    </div>
  );
};

export default ChatMessage;
