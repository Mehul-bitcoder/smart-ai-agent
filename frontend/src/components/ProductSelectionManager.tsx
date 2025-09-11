import React, { useState, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Eye,
  EyeOff,
  Trash2,
  ArrowLeft,
  ArrowRight,
  CheckCircle,
  ShoppingCart,
  Heart,
  Share2,
} from "lucide-react";

interface Product {
  name: string;
  price: string;
  url: string;
  featuredImg?: string;
  discounted_price?: string;
  discount_percentage?: string;
  description?: string;
  product_id?: string;
  category?: string;
  brand?: string;
  material?: string;
  // Add metadata field for backend data
  metadata?: {
    product_image?: string;
    [key: string]: any;
  };
}

interface ProductSelectionManagerProps {
  products: Product[];
  onProductSelect: (product: Product) => void;
  onBackToSearch: () => void;
  onClearSelection: () => void;
  selectedProducts: Product[];
  maxSelections?: number;
}

const ProductSelectionManager: React.FC<ProductSelectionManagerProps> = ({
  products,
  onProductSelect,
  onBackToSearch,
  onClearSelection,
  selectedProducts,
  maxSelections = 5,
}) => {
  const [viewMode, setViewMode] = useState<"grid" | "list">("grid");
  const [sortBy, setSortBy] = useState<"name" | "price" | "relevance">(
    "relevance"
  );

  const handleProductSelect = useCallback(
    (product: Product) => {
      onProductSelect(product);
    },
    [onProductSelect]
  );

  const handleSortChange = useCallback(
    (newSortBy: "name" | "price" | "relevance") => {
      setSortBy(newSortBy);
    },
    []
  );

  const sortedProducts = React.useMemo(() => {
    const sorted = [...products];
    switch (sortBy) {
      case "name":
        return sorted.sort((a, b) => a.name.localeCompare(b.name));
      case "price":
        return sorted.sort((a, b) => parseFloat(a.price) - parseFloat(b.price));
      case "relevance":
      default:
        return sorted; // Keep original order for relevance
    }
  }, [products, sortBy]);

  const canSelectMore = selectedProducts.length < maxSelections;

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -20 }}
      className="w-full space-y-4"
    >
      {/* Header with Controls */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 p-4 bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700">
        {/* Left side - Back button and title */}
        <div className="flex items-center gap-3">
          <motion.button
            onClick={onBackToSearch}
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            className="p-2 bg-gray-100 dark:bg-gray-700 hover:bg-gray-200 dark:hover:bg-gray-600 rounded-lg transition-colors duration-200"
          >
            <ArrowLeft className="w-4 h-4 text-gray-600 dark:text-gray-300" />
          </motion.button>
          <div>
            <h3 className="text-lg font-semibold text-gray-900 dark:text-gray-100">
              Product Selection
            </h3>
            <p className="text-sm text-gray-600 dark:text-gray-400">
              {selectedProducts.length} of {maxSelections} products selected
            </p>
          </div>
        </div>

        {/* Right side - Controls */}
        <div className="flex items-center gap-3">
          {/* View Mode Toggle */}
          <div className="flex bg-gray-100 dark:bg-gray-700 rounded-lg p-1">
            <button
              onClick={() => setViewMode("grid")}
              className={`p-2 rounded-md transition-all duration-200 ${
                viewMode === "grid"
                  ? "bg-white dark:bg-gray-600 text-gray-900 dark:text-gray-100 shadow-sm"
                  : "text-gray-500 dark:text-gray-400 hover:text-gray-700 dark:hover:text-gray-200"
              }`}
            >
              <div className="w-4 h-4 grid grid-cols-2 gap-0.5">
                <div className="w-1.5 h-1.5 bg-current rounded-sm" />
                <div className="w-1.5 h-1.5 bg-current rounded-sm" />
                <div className="w-1.5 h-1.5 bg-current rounded-sm" />
                <div className="w-1.5 h-1.5 bg-current rounded-sm" />
              </div>
            </button>
            <button
              onClick={() => setViewMode("list")}
              className={`p-2 rounded-md transition-all duration-200 ${
                viewMode === "list"
                  ? "bg-white dark:bg-gray-600 text-gray-900 dark:text-gray-100 shadow-sm"
                  : "text-gray-500 dark:text-gray-400 hover:text-gray-700 dark:hover:text-gray-200"
              }`}
            >
              <div className="w-4 h-4 flex flex-col gap-0.5">
                <div className="w-full h-1 bg-current rounded-sm" />
                <div className="w-full h-1 bg-current rounded-sm" />
                <div className="w-full h-1 bg-current rounded-sm" />
              </div>
            </button>
          </div>

          {/* Sort Dropdown */}
          <select
            value={sortBy}
            onChange={(e) =>
              handleSortChange(e.target.value as "name" | "price" | "relevance")
            }
            className="px-3 py-2 bg-white dark:bg-gray-700 border border-gray-300 dark:border-gray-600 rounded-lg text-sm text-gray-700 dark:text-gray-300 focus:ring-2 focus:ring-blue-500 focus:border-transparent"
          >
            <option value="relevance">Sort by Relevance</option>
            <option value="name">Sort by Name</option>
            <option value="price">Sort by Price</option>
          </select>

          {/* Clear Selection Button */}
          {selectedProducts.length > 0 && (
            <motion.button
              onClick={onClearSelection}
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              className="p-2 bg-red-100 hover:bg-red-200 dark:bg-red-900/20 dark:hover:bg-red-900/30 text-red-600 dark:text-red-400 rounded-lg transition-colors duration-200"
            >
              <Trash2 className="w-4 h-4" />
            </motion.button>
          )}
        </div>
      </div>

      {/* Selection Status Bar */}
      {selectedProducts.length > 0 && (
        <motion.div
          initial={{ opacity: 0, height: 0 }}
          animate={{ opacity: 1, height: "auto" }}
          exit={{ opacity: 0, height: 0 }}
          className="p-4 bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-700 rounded-lg"
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <CheckCircle className="w-5 h-5 text-blue-600 dark:text-blue-400" />
              <div>
                <h4 className="font-medium text-blue-900 dark:text-blue-100">
                  {selectedProducts.length} Product
                  {selectedProducts.length !== 1 ? "s" : ""} Selected
                </h4>
                <p className="text-sm text-blue-700 dark:text-blue-300">
                  {selectedProducts.map((p) => p.name).join(", ")}
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <motion.button
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
                className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg font-medium transition-colors duration-200"
              >
                <Heart className="w-4 h-4 mr-2 inline" />
                Save Selection
              </motion.button>
              <motion.button
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
                className="px-4 py-2 bg-green-600 hover:bg-green-700 text-white rounded-lg font-medium transition-colors duration-200"
              >
                <ShoppingCart className="w-4 h-4 mr-2 inline" />
                Add to Cart
              </motion.button>
            </div>
          </div>
        </motion.div>
      )}

      {/* Products Grid/List */}
      <div
        className={`${
          viewMode === "grid"
            ? "grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4"
            : "space-y-3"
        }`}
      >
        <AnimatePresence>
          {sortedProducts.map((product, index) => {
            const isSelected = selectedProducts.some(
              (p) => p.product_id === product.product_id
            );

            return (
              <motion.div
                key={product.product_id || index}
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.9 }}
                transition={{ delay: index * 0.05 }}
                className={`${
                  viewMode === "list"
                    ? "flex items-center gap-4 p-4 bg-white dark:bg-gray-800 rounded-lg border border-gray-200 dark:border-gray-700"
                    : ""
                }`}
              >
                {/* Product Card or List Item */}
                <div className={`${viewMode === "list" ? "flex-1" : "w-full"}`}>
                  {/* This will be replaced by the actual ProductCard component */}
                  <div className="p-4 bg-gray-50 dark:bg-gray-700 rounded-lg">
                    <div className="flex items-center justify-between mb-2">
                      <h4 className="font-medium text-gray-900 dark:text-gray-100">
                        {product.name}
                      </h4>
                      <div className="flex items-center gap-2">
                        <span className="text-lg font-bold text-gray-900 dark:text-gray-100">
                          ₹{product.discounted_price || product.price}
                        </span>
                        <button
                          onClick={() => handleProductSelect(product)}
                          disabled={!isSelected && !canSelectMore}
                          className={`p-2 rounded-full transition-all duration-200 ${
                            isSelected
                              ? "bg-blue-500 text-white"
                              : canSelectMore
                              ? "bg-gray-200 dark:bg-gray-600 text-gray-600 dark:text-gray-300 hover:bg-blue-100 dark:hover:bg-blue-900/30"
                              : "bg-gray-100 dark:bg-gray-800 text-gray-400 dark:text-gray-500 cursor-not-allowed"
                          }`}
                        >
                          {isSelected ? (
                            <CheckCircle className="w-4 h-4" />
                          ) : (
                            <Eye className="w-4 h-4" />
                          )}
                        </button>
                      </div>
                    </div>
                    {product.description && (
                      <p className="text-sm text-gray-600 dark:text-gray-400 line-clamp-2">
                        {product.description}
                      </p>
                    )}
                  </div>
                </div>
              </motion.div>
            );
          })}
        </AnimatePresence>
      </div>

      {/* Empty State */}
      {products.length === 0 && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="text-center py-12"
        >
          <div className="w-16 h-16 bg-gray-200 dark:bg-gray-700 rounded-full flex items-center justify-center mx-auto mb-4">
            <EyeOff className="w-8 h-8 text-gray-400 dark:text-gray-500" />
          </div>
          <h3 className="text-lg font-medium text-gray-900 dark:text-gray-100 mb-2">
            No Products Available
          </h3>
          <p className="text-gray-600 dark:text-gray-400 mb-4">
            Try adjusting your search criteria or browse our categories.
          </p>
          <motion.button
            onClick={onBackToSearch}
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg font-medium transition-colors duration-200"
          >
            <ArrowLeft className="w-4 h-4 mr-2 inline" />
            Back to Search
          </motion.button>
        </motion.div>
      )}
    </motion.div>
  );
};

export default ProductSelectionManager;
