import React from "react";
import {
  AIResponse,
  ResponseType,
  FrontendResponseData,
} from "../types/ai-response";
import KnowledgeBlogTemplate from "./KnowledgeBlogTemplate";
import ProductSuggestionTemplate from "./ProductSuggestionTemplate";
import ClarificationTemplate from "./ClarificationTemplate";
import GreetingTemplate from "./GreetingTemplate";

interface AIResponseRendererProps {
  response: AIResponse;
  onActionClick?: (action: string) => void;
  onFollowUpClick?: (question: string) => void;
}

const AIResponseRenderer: React.FC<AIResponseRendererProps> = ({
  response,
  onActionClick,
  onFollowUpClick,
}) => {
  // Helper function to extract content from content blocks
  const getContentByType = (type: string) => {
    const block = response.content_blocks.find((block) => block.type === type);
    return block?.content;
  };

  // Helper function to get tips from content blocks
  const getTips = (): any[] => {
    const tipsBlock = response.content_blocks.find(
      (block) => block.type === "tips"
    );
    return (tipsBlock?.content as any[]) || [];
  };

  // Helper function to get products from content blocks
  const getProducts = (): any[] => {
    const productsBlock = response.content_blocks.find(
      (block) => block.type === "product_card"
    );
    return (productsBlock?.content as any[]) || [];
  };

  // Render different templates based on response type
  const renderTemplate = () => {
    switch (response.response_type) {
      case ResponseType.KNOWLEDGE_BLOG:
        return (
          <KnowledgeBlogTemplate
            query={response.query}
            mainMessage={response.main_message}
            tips={getTips()}
            suggestedActions={response.suggested_actions}
            followUpQuestions={response.follow_up_questions}
            onActionClick={onActionClick}
            onFollowUpClick={onFollowUpClick}
          />
        );

      case ResponseType.MIXED:
        return (
          <KnowledgeBlogTemplate
            query={response.query}
            mainMessage={response.main_message}
            tips={getTips()}
            products={getProducts()}
            suggestedActions={response.suggested_actions}
            followUpQuestions={response.follow_up_questions}
            onActionClick={onActionClick}
            onFollowUpClick={onFollowUpClick}
          />
        );

      case ResponseType.PRODUCT_SUGGESTION:
        return (
          <ProductSuggestionTemplate
            query={response.query}
            knowledgeContext={response.main_message}
            products={getProducts()}
            suggestedActions={response.suggested_actions}
            followUpQuestions={response.follow_up_questions}
            onActionClick={onActionClick}
            onFollowUpClick={onFollowUpClick}
          />
        );

      case ResponseType.CLARIFICATION:
        return (
          <ClarificationTemplate
            query={response.query}
            clarificationQuestion={response.main_message}
            suggestedActions={response.suggested_actions}
            onActionClick={onActionClick}
          />
        );

      case ResponseType.GREETING:
        return (
          <GreetingTemplate
            query={response.query}
            greetingMessage={response.main_message}
            suggestedActions={response.suggested_actions}
            followUpQuestions={response.follow_up_questions}
            onActionClick={onActionClick}
            onFollowUpClick={onFollowUpClick}
          />
        );

      case ResponseType.HELP:
        return (
          <div className="help-template bg-blue-50 border border-blue-200 rounded-lg p-6">
            <h3 className="text-xl font-semibold text-blue-800 mb-4">
              How can I help you?
            </h3>
            <p className="text-blue-700 mb-4">{response.main_message}</p>
            {response.suggested_actions && (
              <div className="space-y-2">
                {response.suggested_actions.map((action, index) => (
                  <button
                    key={index}
                    onClick={() => onActionClick?.(action)}
                    className="w-full text-left p-3 bg-white hover:bg-blue-100 rounded-lg transition-colors text-blue-800 hover:text-blue-900"
                  >
                    {action}
                  </button>
                ))}
              </div>
            )}
          </div>
        );

      case ResponseType.ERROR:
        return (
          <div className="error-template bg-red-50 border border-red-200 rounded-lg p-6">
            <h3 className="text-xl font-semibold text-red-800 mb-4">
              Oops! Something went wrong
            </h3>
            <p className="text-red-700 mb-4">{response.main_message}</p>
            {response.suggested_actions && (
              <div className="flex gap-3">
                {response.suggested_actions.map((action, index) => (
                  <button
                    key={index}
                    onClick={() => onActionClick?.(action)}
                    className="px-4 py-2 bg-red-600 text-white rounded-lg hover:bg-red-700 transition-colors"
                  >
                    {action}
                  </button>
                ))}
              </div>
            )}
          </div>
        );

      default:
        return (
          <div className="default-template bg-gray-50 border border-gray-200 rounded-lg p-6">
            <h3 className="text-xl font-semibold text-gray-800 mb-4">
              Response
            </h3>
            <p className="text-gray-700">{response.main_message}</p>
          </div>
        );
    }
  };

  return (
    <div className="ai-response-renderer">
      {/* Response Header with Performance Info */}
      <div className="mb-4 p-3 bg-gray-50 rounded-lg text-sm text-gray-600">
        <div className="flex items-center justify-between">
          <span>
            Response Type: <strong>{response.response_type}</strong>
          </span>
          <span>
            Confidence:{" "}
            <strong>{(response.confidence * 100).toFixed(1)}%</strong>
          </span>
          <span>
            Tokens: <strong>{response.tokens_used}</strong>
          </span>
          <span>
            Time: <strong>{response.response_time.toFixed(2)}s</strong>
          </span>
        </div>
      </div>

      {/* Main Template */}
      {renderTemplate()}

      {/* Debug Info (only in development) */}
      {process.env.NODE_ENV === "development" && (
        <details className="mt-4 p-3 bg-gray-100 rounded-lg text-xs">
          <summary className="cursor-pointer font-medium text-gray-700">
            Debug Info
          </summary>
          <pre className="mt-2 text-gray-600 overflow-auto">
            {JSON.stringify(response, null, 2)}
          </pre>
        </details>
      )}
    </div>
  );
};

export default AIResponseRenderer;
