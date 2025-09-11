import React from "react";
import { motion } from "framer-motion";
import { Shield, Home, Heart, ArrowRight, Star, Sparkles, CheckCircle } from "lucide-react";

interface CompetitorRedirectData {
  type: string;
  message: string;
  suggested_actions?: string[];
}

interface CompetitorRedirectResponseProps {
  data: CompetitorRedirectData;
  timestamp: Date;
}

const CompetitorRedirectResponse: React.FC<CompetitorRedirectResponseProps> = ({ data, timestamp }) => {
  const suggestedActions = data.suggested_actions || [
    "Explore Beautiful Homes products",
    "Get design inspiration",
    "Browse our collections"
  ];

  const beautifulHomesFeatures = [
    "Premium furniture & decor",
    "Expert design advice",
    "Quality craftsmanship",
    "Customer satisfaction guarantee",
    "Wide range of styles",
    "Competitive pricing"
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: "easeOut" }}
      className="w-full max-w-4xl"
    >
      {/* Main Container */}
      <div className="bg-gradient-to-br from-rose-50 to-pink-100 dark:from-rose-900/20 dark:to-pink-900/20 rounded-2xl p-6 shadow-lg border border-rose-200/50 dark:border-rose-700/50">
        {/* Header */}
        <div className="flex items-center space-x-3 mb-6">
          <div className="w-10 h-10 bg-gradient-to-r from-rose-500 to-pink-600 rounded-full flex items-center justify-center">
            <Shield className="w-5 h-5 text-white" />
          </div>
          <div>
            <h3 className="text-lg font-semibold text-gray-800 dark:text-gray-100">
              Beautiful Homes Focus
            </h3>
            <p className="text-sm text-gray-600 dark:text-gray-300">
              We specialize in our own premium collections
            </p>
          </div>
        </div>

        {/* Main Message */}
        <div className="mb-6">
          <div className="text-gray-700 dark:text-gray-200 leading-relaxed whitespace-pre-wrap">
            {data.message}
          </div>
        </div>

        {/* Why Beautiful Homes */}
        <div className="mb-6">
          <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-3 flex items-center">
            <Star className="w-4 h-4 mr-2 text-rose-500" />
            Why Choose Beautiful Homes?
          </h4>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {beautifulHomesFeatures.map((feature, index) => (
              <motion.div
                key={index}
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: index * 0.1 }}
                className="flex items-center space-x-2 p-3 bg-white/60 dark:bg-gray-800/60 rounded-lg border border-rose-200 dark:border-rose-700"
              >
                <CheckCircle className="w-4 h-4 text-rose-500" />
                <span className="text-sm text-gray-600 dark:text-gray-300">{feature}</span>
              </motion.div>
            ))}
          </div>
        </div>

        {/* Alternative Actions */}
        <div className="mb-6">
          <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-3 flex items-center">
            <Heart className="w-4 h-4 mr-2 text-rose-500" />
            What We Can Help You With
          </h4>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {suggestedActions.map((action, index) => (
              <motion.button
                key={index}
                whileHover={{ scale: 1.02 }}
                whileTap={{ scale: 0.98 }}
                className="flex items-center justify-center space-x-2 px-4 py-3 bg-white dark:bg-gray-800 rounded-xl border border-rose-200 dark:border-rose-700 hover:border-rose-300 dark:hover:border-rose-600 hover:shadow-md transition-all duration-200 text-sm font-medium text-gray-700 dark:text-gray-200"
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
            className="inline-flex items-center space-x-2 px-6 py-3 bg-gradient-to-r from-rose-500 to-pink-600 text-white rounded-xl font-medium hover:from-rose-600 hover:to-pink-700 transition-all duration-200 shadow-lg hover:shadow-xl cursor-pointer"
          >
            <Home className="w-4 h-4" />
            <span>Explore Beautiful Homes</span>
            <Sparkles className="w-4 h-4" />
          </motion.div>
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

export default CompetitorRedirectResponse;
