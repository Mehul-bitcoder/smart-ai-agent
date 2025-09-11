import React from "react";
import { motion } from "framer-motion";
import { AlertCircle, Home, Palette, Lightbulb, ArrowRight, Sparkles, Target } from "lucide-react";

interface InvalidQueryData {
  type: string;
  message: string;
  suggested_actions?: string[];
}

interface InvalidQueryResponseProps {
  data: InvalidQueryData;
  timestamp: Date;
}

const InvalidQueryResponse: React.FC<InvalidQueryResponseProps> = ({ data, timestamp }) => {
  const suggestedActions = data.suggested_actions || [
    "Get home decor tips",
    "Browse furniture",
    "Ask design questions"
  ];

  const homeDecorTopics = [
    "Living room design",
    "Bedroom styling",
    "Kitchen organization",
    "Color schemes",
    "Furniture selection",
    "Space planning"
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: "easeOut" }}
      className="w-full max-w-4xl"
    >
      {/* Main Container */}
      <div className="bg-gradient-to-br from-slate-50 to-gray-100 dark:from-slate-900/20 dark:to-gray-900/20 rounded-2xl p-6 shadow-lg border border-slate-200/50 dark:border-slate-700/50">
        {/* Header */}
        <div className="flex items-center space-x-3 mb-6">
          <div className="w-10 h-10 bg-gradient-to-r from-slate-500 to-gray-600 rounded-full flex items-center justify-center">
            <AlertCircle className="w-5 h-5 text-white" />
          </div>
          <div>
            <h3 className="text-lg font-semibold text-gray-800 dark:text-gray-100">
              Home Decor Focus
            </h3>
            <p className="text-sm text-gray-600 dark:text-gray-300">
              I'm your specialized home decoration assistant
            </p>
          </div>
        </div>

        {/* Main Message */}
        <div className="mb-6">
          <div className="text-gray-700 dark:text-gray-200 leading-relaxed whitespace-pre-wrap">
            {data.message}
          </div>
        </div>

        {/* What I Can Help With */}
        <div className="mb-6">
          <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-3 flex items-center">
            <Target className="w-4 h-4 mr-2 text-slate-500" />
            I'm Here to Help With:
          </h4>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {homeDecorTopics.map((topic, index) => (
              <motion.div
                key={index}
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: index * 0.1 }}
                className="flex items-center space-x-2 p-3 bg-white/60 dark:bg-gray-800/60 rounded-lg border border-slate-200 dark:border-slate-700"
              >
                <div className="w-2 h-2 bg-slate-400 rounded-full"></div>
                <span className="text-sm text-gray-600 dark:text-gray-300">{topic}</span>
              </motion.div>
            ))}
          </div>
        </div>

        {/* Alternative Actions */}
        <div className="mb-6">
          <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-3 flex items-center">
            <Lightbulb className="w-4 h-4 mr-2 text-slate-500" />
            Let's Get Started
          </h4>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {suggestedActions.map((action, index) => (
              <motion.button
                key={index}
                whileHover={{ scale: 1.02 }}
                whileTap={{ scale: 0.98 }}
                className="flex items-center justify-center space-x-2 px-4 py-3 bg-white dark:bg-gray-800 rounded-xl border border-slate-200 dark:border-slate-700 hover:border-slate-300 dark:hover:border-slate-600 hover:shadow-md transition-all duration-200 text-sm font-medium text-gray-700 dark:text-gray-200"
              >
                <span>{action}</span>
                <ArrowRight className="w-4 h-4" />
              </motion.button>
            ))}
          </div>
        </div>

        {/* Call to Action */}
        <div className="text-center">
          <motion.div
            initial={{ scale: 0.95 }}
            animate={{ scale: 1 }}
            transition={{ delay: 0.5 }}
            className="inline-flex items-center space-x-2 px-6 py-3 bg-gradient-to-r from-slate-500 to-gray-600 text-white rounded-xl font-medium hover:from-slate-600 hover:to-gray-700 transition-all duration-200 shadow-lg hover:shadow-xl cursor-pointer"
          >
            <Home className="w-4 h-4" />
            <span>Ask About Home Decor</span>
            <Sparkles className="w-4 h-4" />
          </motion.div>
        </div>

        {/* Helpful Examples */}
        <div className="mt-6 p-4 bg-white/40 dark:bg-gray-800/40 rounded-lg border border-slate-200 dark:border-slate-700">
          <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-2 flex items-center">
            <Palette className="w-4 h-4 mr-2 text-slate-500" />
            Try asking about:
          </h4>
          <div className="text-xs text-gray-600 dark:text-gray-400 space-y-1">
            <p>• "How can I style my living room?"</p>
            <p>• "What colors work well for a bedroom?"</p>
            <p>• "Show me modern dining table options"</p>
            <p>• "I need help choosing a sofa"</p>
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

export default InvalidQueryResponse;
