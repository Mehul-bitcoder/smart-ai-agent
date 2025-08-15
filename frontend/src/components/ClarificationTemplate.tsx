import React from "react";
import { ClarificationTemplateProps } from "../types/ai-response";

const ClarificationTemplate: React.FC<ClarificationTemplateProps> = ({
  query,
  clarificationQuestion,
  suggestedActions,
  onActionClick,
}) => {
  return (
    <div className="clarification-template bg-white rounded-lg shadow-lg p-6 max-w-4xl mx-auto">
      {/* Header */}
      <div className="mb-6">
        <div className="flex items-center mb-4">
          <div className="w-12 h-12 bg-gradient-to-r from-yellow-500 to-orange-600 rounded-full flex items-center justify-center mr-4">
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
                d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
              />
            </svg>
          </div>
          <div>
            <h2 className="text-2xl font-bold text-gray-800">
              Need More Information
            </h2>
            <p className="text-gray-600">Your query: "{query}"</p>
          </div>
        </div>
      </div>

      {/* Clarification Question */}
      <div className="mb-8">
        <div className="bg-gradient-to-r from-yellow-50 to-orange-50 border-l-4 border-yellow-500 p-6 rounded-r-lg">
          <h3 className="text-lg font-semibold text-yellow-800 mb-3">
            To help you better, I need to know:
          </h3>
          <p className="text-lg text-gray-800 leading-relaxed">
            {clarificationQuestion}
          </p>
        </div>
      </div>

      {/* Helpful Tips */}
      <div className="mb-8">
        <h3 className="text-xl font-semibold text-gray-800 mb-4 flex items-center">
          <svg
            className="w-5 h-5 text-blue-500 mr-2"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
            />
          </svg>
          Tips for Better Results
        </h3>
        <div className="grid gap-4 md:grid-cols-2">
          <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
            <h4 className="font-semibold text-blue-800 mb-2">Be Specific</h4>
            <p className="text-blue-700 text-sm">
              Include details like room type, style preferences, or budget
              range.
            </p>
          </div>
          <div className="bg-green-50 border border-green-200 rounded-lg p-4">
            <h4 className="font-semibold text-green-800 mb-2">Add Context</h4>
            <p className="text-green-700 text-sm">
              Mention existing furniture, color schemes, or specific challenges.
            </p>
          </div>
        </div>
      </div>

      {/* Suggested Actions */}
      {suggestedActions && suggestedActions.length > 0 && (
        <div className="mb-6">
          <h3 className="text-lg font-semibold text-gray-800 mb-3">
            What would you like to do?
          </h3>
          <div className="flex flex-wrap gap-3">
            {suggestedActions.map((action, index) => (
              <button
                key={index}
                onClick={() => onActionClick?.(action)}
                className="px-4 py-2 bg-yellow-600 text-white rounded-lg hover:bg-yellow-700 transition-colors text-sm font-medium"
              >
                {action}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Example Queries */}
      <div className="mb-6">
        <h3 className="text-lg font-semibold text-gray-800 mb-3">
          Example queries to try:
        </h3>
        <div className="space-y-2">
          <div className="p-3 bg-gray-50 rounded-lg">
            <p className="text-sm text-gray-700">
              "I need living room furniture for a modern apartment with a $2000
              budget"
            </p>
          </div>
          <div className="p-3 bg-gray-50 rounded-lg">
            <p className="text-sm text-gray-700">
              "Help me choose bedroom lighting that creates a cozy atmosphere"
            </p>
          </div>
          <div className="p-3 bg-gray-50 rounded-lg">
            <p className="text-sm text-gray-700">
              "What are the best sofa options for a family with kids and pets?"
            </p>
          </div>
        </div>
      </div>

      {/* Footer */}
      <div className="border-t border-gray-200 pt-4">
        <p className="text-sm text-gray-500 text-center">
          💡 The more specific you are, the better I can help you find the
          perfect solutions!
        </p>
      </div>
    </div>
  );
};

export default ClarificationTemplate;
