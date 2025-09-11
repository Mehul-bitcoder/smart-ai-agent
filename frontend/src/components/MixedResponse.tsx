import React from "react";
import { motion } from "framer-motion";
import {
  Layers,
  Package,
  Lightbulb,
  ArrowRight,
  Star,
  Sparkles,
  Grid,
} from "lucide-react";

interface Product {
  name: string;
  price: string;
  url: string;
  featuredImg?: string;
  discounted_price?: string;
  discount_percentage?: string;
  // Add metadata field for backend data
  metadata?: {
    product_image?: string;
    [key: string]: any;
  };
}

interface BlogContent {
  title: string;
  content: string;
  key_points?: string[];
  url?: string;
  category?: string;
}

interface MixedData {
  type: string;
  message: string;
  products?: Product[];
  blogs?: BlogContent[];
  suggested_actions?: string[];
}

interface MixedResponseProps {
  data: MixedData;
  timestamp: Date;
  onCategoryClick?: (category: string) => void;
}

const MixedResponse: React.FC<MixedResponseProps> = ({
  data,
  timestamp,
  onCategoryClick,
}) => {
  const products = data.products || [];
  const blogs = data.blogs || [];
  const suggestedActions = data.suggested_actions || [
    "Browse more products",
    "Get more design tips",
    "Ask for recommendations",
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: "easeOut" }}
      className="w-full max-w-6xl"
    >
      {/* Main Container */}
      <div className="bg-gradient-to-br from-violet-50 to-purple-100 dark:from-violet-900/20 dark:to-purple-900/20 rounded-2xl p-6 shadow-lg border border-violet-200/50 dark:border-violet-700/50">
        {/* Header */}
        <div className="flex items-center space-x-3 mb-6">
          <div className="w-10 h-10 bg-gradient-to-r from-violet-500 to-purple-600 rounded-full flex items-center justify-center">
            <Layers className="w-5 h-5 text-white" />
          </div>
          <div>
            <h3 className="text-lg font-semibold text-gray-800 dark:text-gray-100">
              Products & Design Tips
            </h3>
            <p className="text-sm text-gray-600 dark:text-gray-300">
              The perfect blend of inspiration and options
            </p>
          </div>
        </div>

        {/* Main Message */}
        <div className="mb-6">
          <div className="text-gray-700 dark:text-gray-200 leading-relaxed whitespace-pre-wrap">
            {data.message}
          </div>
        </div>

        {/* Content Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
          {/* Products Section */}
          {products.length > 0 && (
            <motion.div
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.2 }}
            >
              <h4 className="text-lg font-semibold text-gray-800 dark:text-gray-100 mb-4 flex items-center">
                <Package className="w-5 h-5 mr-2 text-violet-500" />
                Recommended Products
              </h4>
              <div className="space-y-3">
                {products.slice(0, 3).map((product, index) => (
                  <motion.div
                    key={index}
                    whileHover={{ scale: 1.02 }}
                    className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-violet-200 dark:border-violet-700 hover:shadow-md transition-all duration-200"
                  >
                    <div className="flex items-center space-x-3">
                      {product.metadata?.product_image && (
                        <img
                          src={`https://www.beautifulhomes.asianpaints.com${product.metadata.product_image}`}
                          alt={product.name}
                          className="w-12 h-12 rounded-lg object-cover"
                        />
                      )}
                      <div className="flex-1">
                        <h5 className="font-medium text-gray-800 dark:text-gray-100 text-sm">
                          {product.name}
                        </h5>
                        <div className="flex items-center space-x-2 mt-1">
                          <span className="text-sm font-semibold text-violet-600 dark:text-violet-400">
                            {product.price}
                          </span>
                          {product.discounted_price && (
                            <span className="text-xs text-gray-500 line-through">
                              {product.discounted_price}
                            </span>
                          )}
                        </div>
                      </div>
                      <button className="text-violet-600 dark:text-violet-400 hover:text-violet-700 dark:hover:text-violet-300">
                        <ArrowRight className="w-4 h-4" />
                      </button>
                    </div>
                  </motion.div>
                ))}
              </div>
            </motion.div>
          )}

          {/* Tips Section */}
          {blogs.length > 0 && (
            <motion.div
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.3 }}
            >
              <h4 className="text-lg font-semibold text-gray-800 dark:text-gray-100 mb-4 flex items-center">
                <Lightbulb className="w-5 h-5 mr-2 text-violet-500" />
                Design Tips & Ideas
              </h4>
              <div className="space-y-3">
                {blogs.slice(0, 3).map((blog, index) => (
                  <motion.div
                    key={index}
                    whileHover={{ scale: 1.02 }}
                    className="bg-white dark:bg-gray-800 rounded-lg p-4 border border-violet-200 dark:border-violet-700 hover:shadow-md transition-all duration-200"
                  >
                    <div className="flex items-start space-x-3">
                      <div className="w-8 h-8 bg-violet-100 dark:bg-violet-900 rounded-full flex items-center justify-center flex-shrink-0">
                        <Star className="w-4 h-4 text-violet-600 dark:text-violet-400" />
                      </div>
                      <div className="flex-1">
                        <h5 className="font-medium text-gray-800 dark:text-gray-100 text-sm mb-1">
                          {blog.title}
                        </h5>
                        <p className="text-xs text-gray-600 dark:text-gray-300 leading-relaxed">
                          {blog.content.length > 100
                            ? `${blog.content.substring(0, 100)}...`
                            : blog.content}
                        </p>
                        {blog.category && (
                          <span className="inline-block mt-2 px-2 py-1 bg-violet-100 dark:bg-violet-900 text-violet-800 dark:text-violet-200 text-xs rounded-full">
                            {blog.category}
                          </span>
                        )}
                      </div>
                    </div>
                  </motion.div>
                ))}
              </div>
            </motion.div>
          )}
        </div>

        {/* Suggested Actions */}
        <div>
          <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-3 flex items-center">
            <Sparkles className="w-4 h-4 mr-2 text-violet-500" />
            Explore More
          </h4>
          <div className="flex flex-wrap gap-3">
            {suggestedActions.map((action, index) => (
              <motion.button
                key={index}
                whileHover={{ scale: 1.02 }}
                whileTap={{ scale: 0.98 }}
                className="inline-flex items-center space-x-2 px-4 py-2 bg-white dark:bg-gray-800 rounded-lg border border-violet-200 dark:border-violet-700 hover:border-violet-300 dark:hover:border-violet-600 hover:shadow-md transition-all duration-200 text-sm font-medium text-gray-700 dark:text-gray-200"
              >
                <span>{action}</span>
                <ArrowRight className="w-3 h-3" />
              </motion.button>
            ))}
          </div>
        </div>

        {/* View All Button */}
        <div className="text-center mt-6">
          <motion.button
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            className="inline-flex items-center space-x-2 px-6 py-3 bg-gradient-to-r from-violet-500 to-purple-600 text-white rounded-xl font-medium hover:from-violet-600 hover:to-purple-700 transition-all duration-200 shadow-lg hover:shadow-xl"
          >
            <Grid className="w-4 h-4" />
            <span>View All Options</span>
            <Sparkles className="w-4 h-4" />
          </motion.button>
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

export default MixedResponse;
