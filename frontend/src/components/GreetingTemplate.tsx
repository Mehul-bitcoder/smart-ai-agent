import React from "react";
import { GreetingTemplateProps } from "../types/ai-response";

const GreetingTemplate: React.FC<GreetingTemplateProps> = ({
  query,
  greetingMessage,
  suggestedActions,
  followUpQuestions,
  onActionClick,
  onFollowUpClick,
}) => {
  return (
    <div className="greeting-template bg-white rounded-lg shadow-lg p-6 max-w-4xl mx-auto">
      {/* Header */}
      <div className="mb-6">
        <div className="flex items-center mb-4">
          <div className="w-12 h-12 bg-gradient-to-r from-green-500 to-teal-600 rounded-full flex items-center justify-center mr-4">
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
                d="M18.364 5.636l-3.536 3.536m0 5.656l3.536 3.536M9.172 9.172L5.636 5.636m3.536 9.192L5.636 18.364M12 2.25a9.75 9.75 0 100 19.5 9.75 9.75 0 000-19.5z"
              />
            </svg>
          </div>
          <div>
            <h2 className="text-2xl font-bold text-gray-800">
              Welcome to Beautiful Homes!
            </h2>
            <p className="text-gray-600">Your message: "{query}"</p>
          </div>
        </div>
      </div>

      {/* Greeting Message */}
      <div className="mb-8">
        <div className="bg-gradient-to-r from-green-50 to-teal-50 border-l-4 border-green-500 p-6 rounded-r-lg">
          <p className="text-lg text-gray-800 leading-relaxed">
            {greetingMessage}
          </p>
        </div>
      </div>

      {/* What I Can Help You With */}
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
              d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"
            />
          </svg>
          What I Can Help You With
        </h3>
        <div className="grid gap-4 md:grid-cols-3">
          <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 text-center">
            <div className="w-12 h-12 bg-blue-500 rounded-full flex items-center justify-center mx-auto mb-3">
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
                  d="M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.746 0 3.332.477 4.5 1.253v13C19.832 18.477 18.246 18 16.5 18c-1.746 0-3.332.477-4.5 1.253"
                />
              </svg>
            </div>
            <h4 className="font-semibold text-blue-800 mb-2">
              Home Decor Tips
            </h4>
            <p className="text-blue-700 text-sm">
              Get expert advice on interior design, color schemes, and styling
              tips.
            </p>
          </div>
          <div className="bg-purple-50 border border-purple-200 rounded-lg p-4 text-center">
            <div className="w-12 h-12 bg-purple-500 rounded-full flex items-center justify-center mx-auto mb-3">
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
            <h4 className="font-semibold text-purple-800 mb-2">
              Product Recommendations
            </h4>
            <p className="text-purple-700 text-sm">
              Find the perfect furniture and decor items for your space.
            </p>
          </div>
          <div className="bg-green-50 border border-green-200 rounded-lg p-4 text-center">
            <div className="w-12 h-12 bg-green-500 rounded-full flex items-center justify-center mx-auto mb-3">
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
                  d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"
                />
              </svg>
            </div>
            <h4 className="font-semibold text-green-800 mb-2">
              Expert Guidance
            </h4>
            <p className="text-green-700 text-sm">
              Learn from professional designers and home decor experts.
            </p>
          </div>
        </div>
      </div>

      {/* Suggested Actions */}
      {suggestedActions && suggestedActions.length > 0 && (
        <div className="mb-6">
          <h3 className="text-lg font-semibold text-gray-800 mb-3">
            Get Started
          </h3>
          <div className="flex flex-wrap gap-3">
            {suggestedActions.map((action, index) => (
              <button
                key={index}
                onClick={() => onActionClick?.(action)}
                className="px-4 py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 transition-colors text-sm font-medium"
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
            Popular Questions
          </h3>
          <div className="space-y-2">
            {followUpQuestions.map((question, index) => (
              <button
                key={index}
                onClick={() => onFollowUpClick?.(question)}
                className="w-full text-left p-3 bg-gray-50 hover:bg-gray-100 rounded-lg transition-colors text-sm text-gray-700 hover:text-green-600"
              >
                {question}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Quick Start Guide */}
      <div className="mb-6">
        <h3 className="text-lg font-semibold text-gray-800 mb-3">
          Quick Start Guide
        </h3>
        <div className="bg-gray-50 rounded-lg p-4">
          <ol className="list-decimal list-inside space-y-2 text-sm text-gray-700">
            <li>Tell me about your space (room type, size, style)</li>
            <li>Share your budget and preferences</li>
            <li>Ask specific questions about design challenges</li>
            <li>Get personalized tips and product suggestions</li>
          </ol>
        </div>
      </div>

      {/* Footer */}
      <div className="border-t border-gray-200 pt-4">
        <p className="text-sm text-gray-500 text-center">
          🏠 I'm here to help you create the home of your dreams!
        </p>
      </div>
    </div>
  );
};

export default GreetingTemplate;
