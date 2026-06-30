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
  MessageCircle,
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
  onFollowUpClick?: (question: string) => void;
}

const GreetingResponse: React.FC<GreetingResponseProps> = ({
  data,
  timestamp,
  onFollowUpClick,
}) => {
  const followUpQuestions = data.follow_up_questions || [];

  console.log("GreetingResponse rendered:", {
    data,
    followUpQuestions,
    followUpQuestionsLength: followUpQuestions.length,
  });

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: "easeOut" }}
      className="w-full max-w-md"
    >
      {/* Debug info */}
      <div className="text-xs text-gray-500 mb-2">
        DEBUG: Data keys: {Object.keys(data).join(", ")} | Follow-ups:{" "}
        {followUpQuestions.length}
      </div>

      {/* Minimal Greeting Container */}
      <div className="bg-white/90 dark:bg-gray-800/90 backdrop-blur-sm rounded-2xl p-4 shadow-lg border border-gray-200/50 dark:border-gray-600/50">
        {/* Main Message */}
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="mb-4"
        >
          <div className="text-gray-700 dark:text-gray-200 leading-relaxed whitespace-pre-wrap text-sm">
            {data.message}
          </div>
        </motion.div>

        {/* Follow-up Questions as Chips */}
        {followUpQuestions.length > 0 ? (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.2 }}
            className="space-y-2"
          >
            <div className="flex items-center space-x-2 mb-2">
              <MessageCircle className="w-4 h-4 text-blue-500" />
              <span className="text-xs font-medium text-gray-600 dark:text-gray-400">
                Quick questions:
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              {followUpQuestions.map((question, index) => (
                <motion.button
                  key={index}
                  initial={{ opacity: 0, scale: 0.8 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={{ delay: 0.3 + index * 0.1 }}
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                  onClick={() => onFollowUpClick?.(question)}
                  className="px-3 py-1.5 bg-blue-50 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300 text-xs rounded-full border border-blue-200 dark:border-blue-700 hover:bg-blue-100 dark:hover:bg-blue-900/50 transition-colors cursor-pointer"
                >
                  {question}
                </motion.button>
              ))}
            </div>
          </motion.div>
        ) : (
          <div className="text-red-500 text-xs">
            DEBUG: No follow-up questions found. Length:{" "}
            {followUpQuestions.length}
          </div>
        )}
      </div>

      {/* Timestamp */}
      <div className="text-xs text-gray-500 dark:text-gray-400 mt-1 ml-1">
        {timestamp.toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        })}
      </div>
    </motion.div>
  );
};

export default GreetingResponse;
