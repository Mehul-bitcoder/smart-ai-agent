import React, { useState } from "react";
import { motion } from "framer-motion";
import { Brain, MessageCircle, Lightbulb, CheckCircle } from "lucide-react";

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
}

const ConversationalResponse: React.FC<ConversationalResponseProps> = ({
  data,
}) => {
  const [showThinking, setShowThinking] = useState(false);
  const [showSources, setShowSources] = useState(false);

  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.8) return "text-green-500";
    if (confidence >= 0.6) return "text-yellow-500";
    return "text-red-500";
  };

  const getConfidenceText = (confidence: number) => {
    if (confidence >= 0.8) return "High";
    if (confidence >= 0.6) return "Medium";
    return "Low";
  };

  return (
    <div className="space-y-4">
      {/* Main Response */}
      <div className="prose prose-sm max-w-none dark:prose-invert">
        <div className="whitespace-pre-wrap text-gray-800 dark:text-gray-200">
          {data.message}
        </div>
      </div>

      {/* Follow-up Questions */}
      {data.follow_up_questions && data.follow_up_questions.length > 0 && (
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="bg-blue-50 dark:bg-blue-900/20 rounded-lg p-4 border border-blue-200 dark:border-blue-800"
        >
          <div className="flex items-center space-x-2 mb-3">
            <MessageCircle className="w-4 h-4 text-blue-600 dark:text-blue-400" />
            <h4 className="text-sm font-medium text-blue-800 dark:text-blue-200">
              Follow-up Questions
            </h4>
          </div>
          <ul className="space-y-2">
            {data.follow_up_questions.map((question, index) => (
              <li
                key={index}
                className="text-sm text-blue-700 dark:text-blue-300 flex items-start space-x-2"
              >
                <span className="text-blue-500 dark:text-blue-400 mt-1">•</span>
                <span>{question}</span>
              </li>
            ))}
          </ul>
        </motion.div>
      )}

      {/* Debug Information (Collapsible) */}
      <div className="space-y-2">
        {/* Thinking Process */}
        {data.thinking && (
          <motion.button
            onClick={() => setShowThinking(!showThinking)}
            className="w-full text-left p-3 bg-gray-50 dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 hover:bg-gray-100 dark:hover:bg-gray-700 transition-colors"
            whileHover={{ scale: 1.01 }}
            whileTap={{ scale: 0.99 }}
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <Brain className="w-4 h-4 text-purple-600 dark:text-purple-400" />
                <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                  AI Thinking Process
                </span>
              </div>
              <motion.div
                animate={{ rotate: showThinking ? 180 : 0 }}
                transition={{ duration: 0.2 }}
              >
                <svg
                  className="w-4 h-4 text-gray-500"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M19 9l-7 7-7-7"
                  />
                </svg>
              </motion.div>
            </div>
            {showThinking && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                className="mt-3 pt-3 border-t border-gray-200 dark:border-gray-700"
              >
                <p className="text-xs text-gray-600 dark:text-gray-400 italic">
                  {data.thinking}
                </p>
              </motion.div>
            )}
          </motion.button>
        )}

        {/* Sources Used */}
        {data.sources_used && data.sources_used.length > 0 && (
          <motion.button
            onClick={() => setShowSources(!showSources)}
            className="w-full text-left p-3 bg-gray-50 dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700 hover:bg-gray-100 dark:hover:bg-gray-700 transition-colors"
            whileHover={{ scale: 1.01 }}
            whileTap={{ scale: 0.99 }}
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <Lightbulb className="w-4 h-4 text-orange-600 dark:text-orange-400" />
                <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
                  Sources Used ({data.sources_used.length})
                </span>
              </div>
              <motion.div
                animate={{ rotate: showSources ? 180 : 0 }}
                transition={{ duration: 0.2 }}
              >
                <svg
                  className="w-4 h-4 text-gray-500"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M19 9l-7 7-7-7"
                  />
                </svg>
              </motion.div>
            </div>
            {showSources && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                className="mt-3 pt-3 border-t border-gray-200 dark:border-gray-700"
              >
                <ul className="space-y-1">
                  {data.sources_used.map((source, index) => (
                    <li
                      key={index}
                      className="text-xs text-gray-600 dark:text-gray-400 flex items-center space-x-2"
                    >
                      <CheckCircle className="w-3 h-3 text-green-500" />
                      <span>{source}</span>
                    </li>
                  ))}
                </ul>
              </motion.div>
            )}
          </motion.button>
        )}

        {/* Confidence and Context */}
        <div className="flex items-center justify-between text-xs text-gray-500 dark:text-gray-400">
          <div className="flex items-center space-x-4">
            <span className="flex items-center space-x-1">
              <span>Confidence:</span>
              <span
                className={`font-medium ${getConfidenceColor(data.confidence)}`}
              >
                {getConfidenceText(data.confidence)} (
                {Math.round(data.confidence * 100)}%)
              </span>
            </span>
            {data.conversation_context.current_topic && (
              <span className="flex items-center space-x-1">
                <span>Topic:</span>
                <span className="font-medium text-blue-600 dark:text-blue-400">
                  {data.conversation_context.current_topic}
                </span>
              </span>
            )}
          </div>
          {data.conversation_context.clarification_needed && (
            <span className="text-orange-600 dark:text-orange-400 font-medium">
              Needs Clarification
            </span>
          )}
        </div>
      </div>
    </div>
  );
};

export default ConversationalResponse;
