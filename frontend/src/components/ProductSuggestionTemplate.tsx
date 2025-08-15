import React from "react";
import { ProductSuggestionTemplateProps } from "../types/ai-response";

const ProductSuggestionTemplate: React.FC<ProductSuggestionTemplateProps> = ({
  query,
  knowledgeContext,
  products,
  suggestedActions,
  followUpQuestions,
  onActionClick,
  onFollowUpClick,
}) => {
  return (
    <div className="product-suggestion-template bg-white rounded-lg shadow-lg p-6 max-w-4xl mx-auto">
      {/* Header */}
      <div className="mb-6">
        <div className="flex items-center mb-4">
          <div className="w-12 h-12 bg-gradient-to-r from-purple-500 to-pink-600 rounded-full flex items-center justify-center mr-4">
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
                d="M16 11V7a4 4 0 00-8 0v4M5 9h14l1 12H4L5 9z"
              />
            </svg>
          </div>
          <div>
            <h2 className="text-2xl font-bold text-gray-800">
              Product Recommendations
            </h2>
            <p className="text-gray-600">Your query: "{query}"</p>
          </div>
        </div>
      </div>

      {/* Knowledge Context */}
      <div className="mb-8">
        <div className="bg-gradient-to-r from-purple-50 to-pink-50 border-l-4 border-purple-500 p-6 rounded-r-lg">
          <p className="text-lg text-gray-800 leading-relaxed">
            {knowledgeContext}
          </p>
        </div>
      </div>

      {/* Product Grid */}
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
          Recommended Products
        </h3>
        <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-3">
          {products.map((product, index) => (
            <div
              key={index}
              className="bg-white border border-gray-200 rounded-lg p-4 hover:shadow-lg transition-shadow"
            >
              <div className="mb-4">
                {product.image_url ? (
                  <img
                    src={product.image_url}
                    alt={product.name}
                    className="w-full h-40 object-cover rounded"
                  />
                ) : (
                  <div className="w-full h-40 bg-gray-200 rounded flex items-center justify-center">
                    <svg
                      className="w-16 h-16 text-gray-400"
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

              <h4 className="font-semibold text-gray-800 mb-2 text-lg">
                {product.name}
              </h4>
              <p className="text-gray-600 text-sm mb-3">
                {product.description}
              </p>

              <div className="mb-4">
                <p className="text-xs text-gray-500 mb-2">Why this helps:</p>
                <p className="text-sm text-purple-700 bg-purple-50 p-3 rounded-lg">
                  {product.why_relevant}
                </p>
              </div>

              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center space-x-3">
                  <span className="px-3 py-1 bg-gray-100 text-gray-700 rounded-full text-sm font-medium">
                    {product.category}
                  </span>
                  {product.rating && (
                    <div className="flex items-center">
                      <span className="text-yellow-500 text-lg">★</span>
                      <span className="text-sm text-gray-600 ml-1 font-medium">
                        {product.rating}
                      </span>
                    </div>
                  )}
                </div>
                {product.price && (
                  <span className="font-bold text-xl text-green-600">
                    ${product.price}
                  </span>
                )}
              </div>

              <button className="w-full bg-purple-600 text-white py-2 px-4 rounded-lg hover:bg-purple-700 transition-colors font-medium">
                View Details
              </button>
            </div>
          ))}
        </div>
      </div>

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
                className="px-4 py-2 bg-purple-600 text-white rounded-lg hover:bg-purple-700 transition-colors text-sm font-medium"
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
                className="w-full text-left p-3 bg-gray-50 hover:bg-gray-100 rounded-lg transition-colors text-sm text-gray-700 hover:text-purple-600"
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
          🛍️ These products were selected based on your query and our knowledge
          base
        </p>
      </div>
    </div>
  );
};

export default ProductSuggestionTemplate;
