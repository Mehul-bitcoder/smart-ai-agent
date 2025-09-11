import React from "react";
import { motion } from "framer-motion";
import {
  Home,
  Sparkles,
  ArrowRight,
  Palette,
  Search,
  Lightbulb,
  Heart,
  Star,
} from "lucide-react";

interface GreetingData {
  type: string;
  message: string;
  suggested_actions?: string[];
  follow_up_questions?: string[];
}

interface GreetingResponseProps {
  data: GreetingData;
  timestamp: Date;
}

const GreetingResponse: React.FC<GreetingResponseProps> = ({
  data,
  timestamp,
}) => {
  const suggestedActions = data.suggested_actions || [
    "Browse products",
    "Get design advice",
    "Ask questions",
  ];

  const followUpQuestions = data.follow_up_questions || [
    "What room are you working on?",
    "What's your style preference?",
    "What's your budget range?",
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.6, ease: "easeOut" }}
      className="w-full max-w-xl"
    >
      {/* Main Welcome Container */}
      <div className="bg-gradient-to-br from-gradient-to-br from-amber-50 via-orange-50 to-red-50 dark:from-amber-900/20 dark:via-orange-900/20 dark:to-red-900/20 rounded-2xl p-6 shadow-lg border border-amber-200/50 dark:border-amber-700/50">
        {/* Welcome Header */}
        <motion.div
          initial={{ scale: 0.8, opacity: 0 }}
          animate={{ scale: 1, opacity: 1 }}
          transition={{ delay: 0.2 }}
          className="text-center mb-6"
        >
          <div className="w-16 h-16 bg-gradient-to-r from-amber-500 to-orange-600 rounded-full flex items-center justify-center mx-auto mb-4">
            <Home className="w-8 h-8 text-white" />
          </div>
          <h2 className="text-2xl font-bold text-gray-800 dark:text-gray-100 mb-2">
            Welcome to Beautiful Homes! 🏠
          </h2>
          <p className="text-gray-600 dark:text-gray-300">
            Your personal home decor assistant is here to help
          </p>
        </motion.div>

        {/* Main Message */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
          className="mb-6 text-center"
        >
          <div className="text-gray-700 dark:text-gray-200 leading-relaxed whitespace-pre-wrap text-lg">
            {data.message}
          </div>
        </motion.div>

        {/* Follow-up Questions */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.6 }}
        >
          <h3 className="text-lg font-semibold text-gray-800 dark:text-gray-100 mb-4 flex items-center justify-center">
            <Heart className="w-5 h-5 mr-2 text-amber-500" />
            Quick Start
          </h3>
          <div className="space-y-3">
            {followUpQuestions.map((question, index) => (
              <motion.div
                key={index}
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.7 + index * 0.1 }}
                className="flex items-center space-x-3 p-4 bg-white/60 dark:bg-gray-800/60 rounded-lg border border-amber-200 dark:border-amber-700 hover:bg-white dark:hover:bg-gray-800 transition-colors cursor-pointer group"
              >
                <Star className="w-4 h-4 text-amber-500 group-hover:scale-110 transition-transform" />
                <span className="text-sm text-gray-600 dark:text-gray-300">
                  {question}
                </span>
              </motion.div>
            ))}
          </div>
        </motion.div>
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

export default GreetingResponse;
