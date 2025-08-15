import React from "react";
import { KnowledgeTip, ProductSuggestion } from "../types/ai-response";

interface KnowledgeBlogTemplateProps {
  query: string;
  mainMessage: string;
  tips: KnowledgeTip[];
  products?: ProductSuggestion[];
  suggestedActions?: string[];
  followUpQuestions?: string[];
  onActionClick?: (action: string) => void;
  onFollowUpClick?: (question: string) => void;
}

const KnowledgeBlogTemplate: React.FC<KnowledgeBlogTemplateProps> = ({
  query,
  mainMessage,
  tips,
  products,
  suggestedActions,
  followUpQuestions,
  onActionClick,
  onFollowUpClick,
}) => {
  return (
    <div className="knowledge-blog-template bg-white rounded-lg shadow-lg p-6 max-w-4xl mx-auto">
      {/* Header */}
      <div className="mb-6">
        <div className="flex items-center mb-4">
          <div className="w-12 h-12 bg-gradient-to-r from-blue-500 to-purple-600 rounded-full flex items-center justify-center mr-4">
            <svg
              className="w-6 h-6 text-white"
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
          <div>
            <h2 className="text-2xl font-bold text-gray-800">
              Knowledge & Guidance
            </h2>
            <p className="text-gray-600">Your question: "{query}"</p>
          </div>
        </div>
      </div>

      {/* Main Knowledge Content */}
      <div className="mb-8">
        <div className="bg-gradient-to-r from-blue-50 to-indigo-50 border-l-4 border-blue-500 p-6 rounded-r-lg">
          <p className="text-lg text-gray-800 leading-relaxed">{mainMessage}</p>
        </div>
      </div>

      {/* Practical Tips Section */}
      <div className="mb-8">
        <h3 className="text-xl font-semibold text-gray-800 mb-4 flex items-center">
          <svg
            className="w-5 h-5 text-green-500 mr-2"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"
            />
          </svg>
          Practical Tips & Advice
        </h3>
        <div className="grid gap-4 md:grid-cols-2">
          {tips.map((tip, index) => (
            <div
              key={index}
              className="bg-white border border-gray-200 rounded-lg p-4 hover:shadow-md transition-shadow"
            >
              <div className="flex items-start">
                <div className="w-8 h-8 bg-green-100 rounded-full flex items-center justify-center mr-3 mt-1">
                  <span className="text-green-600 font-semibold text-sm">
                    {index + 1}
                  </span>
                </div>
                <div className="flex-1">
                  <h4 className="font-semibold text-gray-800 mb-2">
                    {tip.title}
                  </h4>
                  <p className="text-gray-600 text-sm mb-3">
                    {tip.description}
                  </p>

                  {/* Tip Metadata */}
                  <div className="flex flex-wrap gap-2">
                    {tip.difficulty && (
                      <span
                        className={`px-2 py-1 rounded-full text-xs font-medium ${
                          tip.difficulty === "beginner"
                            ? "bg-green-100 text-green-800"
                            : tip.difficulty === "intermediate"
                            ? "bg-yellow-100 text-yellow-800"
                            : "bg-red-100 text-red-800"
                        }`}
                      >
                        {tip.difficulty}
                      </span>
                    )}
                    {tip.time_estimate && (
                      <span className="px-2 py-1 bg-blue-100 text-blue-800 rounded-full text-xs font-medium">
                        ⏱️ {tip.time_estimate}
                      </span>
                    )}
                  </div>

                  {/* Materials */}
                  {tip.materials && tip.materials.length > 0 && (
                    <div className="mt-3">
                      <p className="text-xs text-gray-500 mb-1">
                        Materials needed:
                      </p>
                      <div className="flex flex-wrap gap-1">
                        {tip.materials.map(
                          (material: string, matIndex: number) => (
                            <span
                              key={matIndex}
                              className="px-2 py-1 bg-gray-100 text-gray-700 rounded text-xs"
                            >
                              {material}
                            </span>
                          )
                        )}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Product Suggestions (if available) */}
      {products && products.length > 0 && (
        <div className="mb-8">
          <h3 className="text-xl font-semibold text-gray-800 mb-4 flex items-center">
            <svg
              className="w-5 h-5 text-purple-500 mr-2"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M16 11V7a4 4 0 00-8 0v4M5 9h14l1 12H4L5 9z"
              />
            </svg>
            Products to Help You
          </h3>
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {products.map((product, index) => (
              <div
                key={index}
                className="bg-white border border-gray-200 rounded-lg p-4 hover:shadow-md transition-shadow"
              >
                <div className="mb-3">
                  {product.image_url ? (
                    <img
                      src={product.image_url}
                      alt={product.name}
                      className="w-full h-32 object-cover rounded"
                    />
                  ) : (
                    <div className="w-full h-32 bg-gray-200 rounded flex items-center justify-center">
                      <svg
                        className="w-12 h-12 text-gray-400"
                        fill="none"
                        stroke="currentColor"
                        viewBox="0 0 24 24"
                      >
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth={2}
                          d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"
                        />
                      </svg>
                    </div>
                  )}
                </div>

                <h4 className="font-semibold text-gray-800 mb-2">
                  {product.name}
                </h4>
                <p className="text-gray-600 text-sm mb-3">
                  {product.description}
                </p>

                <div className="mb-3">
                  <p className="text-xs text-gray-500 mb-1">Why this helps:</p>
                  <p className="text-sm text-purple-700 bg-purple-50 p-2 rounded">
                    {product.why_relevant}
                  </p>
                </div>

                <div className="flex items-center justify-between">
                  <div className="flex items-center space-x-2">
                    <span className="text-sm text-gray-500">
                      {product.category}
                    </span>
                    {product.rating && (
                      <div className="flex items-center">
                        <span className="text-yellow-500">★</span>
                        <span className="text-sm text-gray-600 ml-1">
                          {product.rating}
                        </span>
                      </div>
                    )}
                  </div>
                  {product.price && (
                    <span className="font-semibold text-lg text-green-600">
                      ${product.price}
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Suggested Actions */}
      {suggestedActions && suggestedActions.length > 0 && (
        <div className="mb-6">
          <h3 className="text-lg font-semibold text-gray-800 mb-3">
            What would you like to do next?
          </h3>
          <div className="flex flex-wrap gap-3">
            {suggestedActions.map((action, index) => (
              <button
                key={index}
                onClick={() => onActionClick?.(action)}
                className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors text-sm font-medium"
              >
                {action}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Follow-up Questions */}
      {followUpQuestions && followUpQuestions.length > 0 && (
        <div className="mb-6">
          <h3 className="text-lg font-semibold text-gray-800 mb-3">
            You might also want to know:
          </h3>
          <div className="space-y-2">
            {followUpQuestions.map((question, index) => (
              <button
                key={index}
                onClick={() => onFollowUpClick?.(question)}
                className="w-full text-left p-3 bg-gray-50 hover:bg-gray-100 rounded-lg transition-colors text-sm text-gray-700 hover:text-blue-600"
              >
                {question}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Footer */}
      <div className="border-t border-gray-200 pt-4">
        <p className="text-sm text-gray-500 text-center">
          💡 This response was generated using our knowledge-first AI assistant
        </p>
      </div>
    </div>
  );
};

export default KnowledgeBlogTemplate;
