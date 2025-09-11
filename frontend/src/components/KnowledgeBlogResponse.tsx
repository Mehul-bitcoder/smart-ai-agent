import React from "react";
import { motion } from "framer-motion";
import { BookOpen, Lightbulb, Sparkles, ArrowRight } from "lucide-react";
import CompactBlogReference from "./CompactBlogReference";

interface BlogContent {
  title: string;
  content: string;
  key_points?: string[];
  url?: string;
  category?: string;
  source?: string;
}

interface KnowledgeBlogData {
  type: string;
  message: string;
  blogs?: BlogContent[];
  source_blogs?: BlogContent[];
  suggested_actions?: string[];
}

interface KnowledgeBlogResponseProps {
  data: KnowledgeBlogData;
  timestamp: Date;
}

const KnowledgeBlogResponse: React.FC<KnowledgeBlogResponseProps> = ({
  data,
  timestamp,
}) => {
  const blogs = data.blogs || data.source_blogs || [];
  const suggestedActions = data.suggested_actions || [
    "Explore more tips",
    "Get personalized advice",
    "Browse related products",
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: "easeOut" }}
      className="w-full max-w-4xl"
    >
      {/* Main Container */}
      <div className="bg-gradient-to-br from-emerald-50 to-teal-100 dark:from-emerald-900/20 dark:to-teal-900/20 rounded-xl p-4 shadow-md border border-emerald-200/50 dark:border-emerald-700/50">
        {/* Header */}
        <div className="flex items-center space-x-3 mb-4">
          <div className="w-8 h-8 bg-gradient-to-r from-emerald-500 to-teal-600 rounded-full flex items-center justify-center">
            <BookOpen className="w-4 h-4 text-white" />
          </div>
          <div>
            <h3 className="text-base font-semibold text-gray-800 dark:text-gray-100">
              Design Inspiration & Tips
            </h3>
            <p className="text-xs text-gray-600 dark:text-gray-300">
              Expert advice to transform your space
            </p>
          </div>
        </div>

        {/* Main Message */}
        <div className="mb-4">
          <div className="text-gray-700 dark:text-gray-200 leading-relaxed whitespace-pre-wrap text-sm">
            {data.message}
          </div>
        </div>

        {/* Compact Blog References */}
        {blogs.length > 0 && (
          <div className="mb-4">
            <h4 className="text-xs font-medium text-gray-700 dark:text-gray-300 mb-3 flex items-center">
              <Lightbulb className="w-3 h-3 mr-2 text-yellow-500" />
              Source Articles
            </h4>
            <div className="space-y-2">
              {blogs.slice(0, 3).map((blog, index) => (
                <motion.div
                  key={index}
                  initial={{ opacity: 0, x: -20 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: index * 0.1 }}
                >
                  <CompactBlogReference
                    blog={blog}
                    className="border-emerald-200 dark:border-emerald-700"
                  />
                </motion.div>
              ))}
            </div>
          </div>
        )}

        {/* Compact Suggested Actions */}
        <div>
          <h4 className="text-xs font-medium text-gray-700 dark:text-gray-300 mb-2 flex items-center">
            <Sparkles className="w-3 h-3 mr-2 text-emerald-500" />
            Explore More
          </h4>
          <div className="flex flex-wrap gap-2">
            {suggestedActions.slice(0, 2).map((action, index) => (
              <motion.button
                key={index}
                whileHover={{ scale: 1.02 }}
                whileTap={{ scale: 0.98 }}
                className="inline-flex items-center space-x-1 px-3 py-1.5 bg-white dark:bg-gray-800 rounded-md border border-emerald-200 dark:border-emerald-700 hover:border-emerald-300 dark:hover:border-emerald-600 hover:shadow-sm transition-all duration-200 text-xs font-medium text-gray-700 dark:text-gray-200"
              >
                <span>{action}</span>
                <ArrowRight className="w-3 h-3" />
              </motion.button>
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

export default KnowledgeBlogResponse;
