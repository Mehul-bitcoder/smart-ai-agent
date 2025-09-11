import React from "react";
import { motion } from "framer-motion";
import { HelpCircle, Lightbulb, ArrowRight, MessageCircle, Search, Palette, Home, DollarSign } from "lucide-react";

interface HelpClarifyData {
  type: string;
  message: string;
  suggested_actions?: string[];
  follow_up_questions?: string[];
}

interface HelpClarifyResponseProps {
  data: HelpClarifyData;
  timestamp: Date;
}

const HelpClarifyResponse: React.FC<HelpClarifyResponseProps> = ({ data, timestamp }) => {
  const suggestedActions = data.suggested_actions || [
    "Browse products",
    "Get design advice", 
    "Ask specific questions"
  ];

  const followUpQuestions = data.follow_up_questions || [
    "What room are you working on?",
    "What's your style preference?",
    "What's your budget range?"
  ];

  const actionIcons = {
    "Browse products": <Search className="w-4 h-4" />,
    "Get design advice": <Palette className="w-4 h-4" />,
    "Ask specific questions": <MessageCircle className="w-4 h-4" />
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: "easeOut" }}
      className="w-full max-w-4xl"
    >
      {/* Main Help Container */}
      <div className="bg-gradient-to-br from-blue-50 to-indigo-100 dark:from-blue-900/20 dark:to-indigo-900/20 rounded-2xl p-6 shadow-lg border border-blue-200/50 dark:border-blue-700/50">
        {/* Header */}
        <div className="flex items-center space-x-3 mb-4">
          <div className="w-10 h-10 bg-gradient-to-r from-blue-500 to-indigo-600 rounded-full flex items-center justify-center">
            <HelpCircle className="w-5 h-5 text-white" />
          </div>
          <div>
            <h3 className="text-lg font-semibold text-gray-800 dark:text-gray-100">
              How can I help you?
            </h3>
            <p className="text-sm text-gray-600 dark:text-gray-300">
              Let me guide you to the perfect solution
            </p>
          </div>
        </div>

        {/* Main Message */}
        <div className="mb-6">
          <div className="text-gray-700 dark:text-gray-200 leading-relaxed whitespace-pre-wrap">
            {data.message}
          </div>
        </div>

        {/* Suggested Actions */}
        <div className="mb-6">
          <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-3 flex items-center">
            <Lightbulb className="w-4 h-4 mr-2 text-yellow-500" />
            Quick Actions
          </h4>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {suggestedActions.map((action, index) => (
              <motion.button
                key={index}
                whileHover={{ scale: 1.02 }}
                whileTap={{ scale: 0.98 }}
                className="flex items-center justify-center space-x-2 px-4 py-3 bg-white dark:bg-gray-800 rounded-xl border border-blue-200 dark:border-blue-700 hover:border-blue-300 dark:hover:border-blue-600 hover:shadow-md transition-all duration-200 text-sm font-medium text-gray-700 dark:text-gray-200"
              >
                {actionIcons[action as keyof typeof actionIcons] || <ArrowRight className="w-4 h-4" />}
                <span>{action}</span>
              </motion.button>
            ))}
          </div>
        </div>

        {/* Follow-up Questions */}
        <div>
          <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-3 flex items-center">
            <MessageCircle className="w-4 h-4 mr-2 text-green-500" />
            Help me understand better
          </h4>
          <div className="space-y-2">
            {followUpQuestions.map((question, index) => (
              <motion.div
                key={index}
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: index * 0.1 }}
                className="flex items-center space-x-3 p-3 bg-white/60 dark:bg-gray-800/60 rounded-lg border border-gray-200 dark:border-gray-700"
              >
                <div className="w-2 h-2 bg-blue-500 rounded-full"></div>
                <span className="text-sm text-gray-600 dark:text-gray-300">{question}</span>
              </motion.div>
            ))}
          </div>
        </div>
      </div>

      {/* Timestamp */}
      <div className="text-xs text-gray-500 dark:text-gray-400 mt-2 ml-2">
        {timestamp.toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        })}
      </div>
    </motion.div>
  );
};

export default HelpClarifyResponse;
