import React, { useState } from "react";
import { motion } from "framer-motion";
import {
  ExternalLink,
  Star,
  Image,
  Heart,
  Check,
  Loader2,
  ArrowRight,
} from "lucide-react";

interface Product {
  name: string;
  price: string;
  url: string;
  featuredImg?: string;
  discounted_price?: string;
  discount_percentage?: string;
  description?: string;
  // New fields for enhanced selection
  product_id?: string;
  category?: string;
  brand?: string;
  material?: string;
  // Add metadata field for image extraction
  metadata?: {
    product_image?: string;
    [key: string]: any;
  };
}

interface ProductCardProps {
  product: Product;
  index: number;
  isSelected?: boolean;
  onSelect?: (product: Product, selected: boolean) => void;
  showSelection?: boolean;
  compact?: boolean;
}

const ProductCard: React.FC<ProductCardProps> = ({
  product,
  index,
  isSelected = false,
  onSelect,
  showSelection = false,
  compact = false,
}) => {
  const [imageLoading, setImageLoading] = useState(true);
  const [imageError, setImageError] = useState(false);

  // Debug logging
  console.log(`ProductCard ${index} received product:`, product);
  console.log(`ProductCard ${index} metadata:`, product.metadata);
  console.log(`ProductCard ${index} featuredImg:`, product.featuredImg);

  // Extract image URL from metadata - prioritize metadata.product_image
  const getImageUrl = () => {
    if (product.metadata?.product_image) {
      const url = `https://www.beautifulhomes.asianpaints.com${product.metadata.product_image}`;
      console.log(`ProductCard ${index} using metadata image:`, url);
      return url;
    }
    // Fallback to featuredImg only if no metadata.product_image
    if (product.featuredImg) {
      const url = `https://www.beautifulhomes.asianpaints.com${product.featuredImg}`;
      console.log(`ProductCard ${index} using featuredImg fallback:`, url);
      return url;
    }
    console.log(`ProductCard ${index} no image found`);
    return null;
  };

  const imageUrl = getImageUrl();

  const handleImageLoad = () => {
    setImageLoading(false);
    setImageError(false);
  };

  const handleImageError = () => {
    setImageLoading(false);
    setImageError(true);
  };

  const handleSelect = () => {
    if (onSelect) {
      onSelect(product, !isSelected);
    }
  };

  const handleViewDetails = () => {
    // This will be handled by the parent component
    if (onSelect) {
      onSelect(product, true); // Select the product when viewing details
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 50, scale: 0.8 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{
        duration: 0.6,
        delay: index * 0.15,
        type: "spring",
        stiffness: 200,
        damping: 20,
      }}
      className={`bg-white dark:bg-gray-800 rounded-lg shadow-sm border transition-all duration-200 group w-full relative max-w-sm min-w-0 ${
        isSelected
          ? "border-blue-500 dark:border-blue-400 shadow-lg shadow-blue-500/20"
          : "border-gray-200 dark:border-gray-700 hover:border-gray-300 dark:hover:border-gray-600"
      } ${compact ? "max-w-xs" : ""} sm:max-w-sm`}
    >
      {/* Selection Checkbox */}
      {showSelection && (
        <div className="absolute top-2 sm:top-3 left-2 sm:left-3 z-20">
          <motion.button
            onClick={handleSelect}
            whileTap={{ scale: 0.9 }}
            className={`w-5 h-5 sm:w-6 sm:h-6 rounded-full border-2 flex items-center justify-center transition-all duration-200 ${
              isSelected
                ? "bg-blue-500 border-blue-500 text-white"
                : "bg-white/90 dark:bg-gray-800/90 border-gray-300 dark:border-gray-600 hover:border-blue-400"
            }`}
          >
            {isSelected && <Check className="w-2.5 h-2.5 sm:w-3 sm:h-3" />}
          </motion.button>
        </div>
      )}

      {/* Heart Icon - moved to right side when selection is shown */}
      <div
        className={`absolute top-2 sm:top-3 z-10 ${
          showSelection ? "right-2 sm:right-3" : "right-2 sm:right-3"
        }`}
      >
        <motion.button
          whileTap={{ scale: 0.9 }}
          className="w-7 h-7 sm:w-8 sm:h-8 bg-white/80 dark:bg-gray-800/80 backdrop-blur-sm rounded-full border border-gray-200 dark:border-gray-600 flex items-center justify-center hover:bg-white dark:hover:bg-gray-700 transition-colors duration-200"
        >
          <Heart className="w-3.5 h-3.5 sm:w-4 sm:h-4 text-gray-400 dark:text-gray-500 hover:text-red-500 transition-colors duration-200" />
        </motion.button>
      </div>

      {/* Discount Label - moved when selection is shown */}
      {product.discount_percentage && (
        <div
          className={`absolute top-2 sm:top-3 z-10 ${
            showSelection ? "left-10 sm:left-12" : "left-2 sm:left-3"
          }`}
        >
          <div className="bg-custom-purple text-white text-xs font-medium tracking-wider leading-3 px-1 sm:px-1.5 py-1 sm:py-1.5 rounded-sm">
            {product.discount_percentage} OFF
          </div>
        </div>
      )}

      {/* Product Image */}
      <div
        className={`${
          compact ? "h-28" : "h-32 sm:h-36"
        } bg-gray-100 dark:bg-gray-700 flex items-center justify-center relative overflow-hidden rounded-t-lg`}
      >
        {/* Loading State */}
        {imageLoading && imageUrl && (
          <div className="absolute inset-0 flex items-center justify-center bg-gray-200 dark:bg-gray-600">
            <div className="flex flex-col items-center space-y-2">
              <Loader2 className="w-6 h-6 sm:w-8 sm:h-8 text-gray-400 animate-spin" />
              <span className="text-xs text-gray-500 dark:text-gray-400">
                Loading...
              </span>
            </div>
          </div>
        )}

        {/* Image */}
        {imageUrl && !imageError ? (
          <img
            src={imageUrl}
            alt={product.name}
            className={`w-full h-full object-cover transition-opacity duration-300 ${
              imageLoading ? "opacity-0" : "opacity-100"
            }`}
            onLoad={handleImageLoad}
            onError={handleImageError}
          />
        ) : null}

        {/* Fallback Placeholder */}
        <div
          className={`text-center z-10 ${
            imageUrl && !imageError ? "hidden" : ""
          }`}
        >
          <div
            className={`${
              compact ? "w-8 h-8 sm:w-10 sm:h-10" : "w-10 h-10 sm:w-12 sm:h-12"
            } bg-gray-300 dark:bg-gray-600 rounded-lg flex items-center justify-center mx-auto mb-2`}
          >
            <Image
              className={`${
                compact ? "w-4 h-4 sm:w-5 sm:h-5" : "w-5 h-5 sm:w-6 sm:h-6"
              } text-gray-500 dark:text-gray-400`}
            />
          </div>
          <p className="text-xs text-gray-500 dark:text-gray-400 font-medium">
            {imageError ? "Image not available" : "Product Image"}
          </p>
        </div>
      </div>

      {/* Product Info */}
      <div
        className={`p-2 sm:p-3 ${compact ? "p-2" : ""} flex-1 flex flex-col`}
      >
        {/* Product Name */}
        <h3
          className={`font-semibold text-gray-900 dark:text-gray-100 leading-tight mb-1 group-hover:text-blue-600 dark:group-hover:text-blue-400 transition-colors duration-200 ${
            compact ? "text-xs" : "text-sm"
          } truncate`}
        >
          {product.name}
        </h3>

        {/* Product Description - always show in one line */}
        {product.description && (
          <p className="text-xs text-gray-500 dark:text-gray-400 mb-2 truncate">
            {product.description}
          </p>
        )}

        {/* Price Section */}
        <div className="flex items-center justify-between mb-2 mt-auto">
          <div className="flex flex-col">
            <div className="flex items-center gap-2">
              <span
                className={`font-bold text-gray-900 dark:text-gray-100 ${
                  compact ? "text-sm" : "text-sm sm:text-base"
                }`}
              >
                ₹{product.discounted_price || product.price}
              </span>
            </div>
            {product.discounted_price &&
              product.discounted_price !== product.price && (
                <div className="flex items-center gap-1">
                  <span
                    className={`text-gray-400 dark:text-gray-500 line-through ${
                      compact ? "text-xs" : "text-xs"
                    }`}
                  >
                    MRP ₹{product.price}
                  </span>
                </div>
              )}
          </div>

          {/* Action Buttons */}
          <div className="flex items-center gap-1 sm:gap-2">
            {/* View Details Button */}
            <motion.button
              onClick={handleViewDetails}
              whileTap={{ scale: 0.95 }}
              className="w-7 h-7 sm:w-8 sm:h-8 bg-blue-500 hover:bg-blue-600 text-white rounded-full flex items-center justify-center transition-colors duration-200 shadow-sm"
            >
              <span className="text-white text-xs sm:text-sm font-bold">i</span>
            </motion.button>

            {/* View Product Page Button - changed from + to -> */}
            <motion.a
              href={`https://www.beautifulhomes.asianpaints.com${
                product.url
                  ? product.url
                      .replace(/\/product\/+/g, "/")
                      .replace(/\/+/g, "/")
                  : ""
              }`}
              target="_blank"
              rel="noopener noreferrer"
              whileTap={{ scale: 0.95 }}
              className="w-7 h-7 sm:w-8 sm:h-8 bg-white dark:bg-gray-700 border border-gray-300 dark:border-gray-600 rounded-full flex items-center justify-center hover:border-gray-400 dark:hover:border-gray-500 transition-colors duration-200"
              onClick={() => {
                console.log("Product URL Debug:", {
                  original: product.url,
                  cleaned: product.url
                    ? product.url.replace(/\/product\//g, "/")
                    : "",
                  final: `https://www.beautifulhomes.asianpaints.com${
                    product.url ? product.url.replace(/\/product\//g, "/") : ""
                  }`,
                });
              }}
            >
              <ArrowRight className="w-3.5 h-3.5 sm:w-4 sm:h-4 text-purple-600" />
            </motion.a>
          </div>
        </div>

        {/* Selection Status Indicator */}
        {isSelected && (
          <motion.div
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            className="mt-2 p-2 bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-700 rounded-lg"
          >
            <div className="flex items-center gap-2">
              <Check className="w-3 h-3 sm:w-4 sm:h-4 text-blue-600 dark:text-blue-400" />
              <span className="text-xs text-blue-700 dark:text-blue-300 font-medium">
                Selected for details
              </span>
            </div>
          </motion.div>
        )}
      </div>
    </motion.div>
  );
};

export default ProductCard;
